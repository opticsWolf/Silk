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
//! | [`SilkKernel::compute_or_detach`] | `Kernel::compute_or_detach` |
//! | [`ComputeOutcome`] | `KernelOutput::{Map, Detached}` |
//! | [`DetachedLive`] | `LiveHandle` |
//! | [`DetachedOutcome`] | `DetachedOutcome` |
//! | [`SilkKernel::cancel_detached`] | `Kernel::cancel_detached` |
//! | [`SilkKernel::on_pulse`] | an exec pulse on the context |
//! | [`PortValues`] | `ValueMap` (inputs) |
//! | [`Outputs`] | `KernelOutput::Map` |
//! | [`NodeError`] | `KernelError::new(message)` |
//! | [`SilkKernel::get_state`] / [`set_state`](SilkKernel::set_state) | `Kernel::get_state` / `set_state` |
//! | [`SilkCx::display`] | `Context::display` |
//! | [`SilkCx::stream`] | `Context::stream` |
//! | [`SilkCx::progress`] | `Context::progress` |
//! | [`ActionOutcome::Reevaluate`] | `ui.execute()` |
//!
//! ## Two ways to answer, one bridge
//!
//! A kind may answer inside [`SilkKernel::compute`] — forty-eight of the
//! fifty-two do — or hand the work to a run and name it (§15.3). The second
//! is one method more, not one seam more: [`SilkKernel::compute_or_detach`]
//! defaults to the first, [`SilkCx::detached_live`] is the only sink a detached
//! run touches, and a detached run still reaches everything through
//! [`SilkCx::wait`]'s single sync→async bridge when it needs to. `silk.agent`,
//! `silk.orchestrator`, `silk.acp_agent` and `silk.sub_agent` (when a host
//! gives it a live sink) use it; their work is minutes long.
//!
//! A kernel is `Send` because the engine may move it to a worker thread for one
//! computation and back (§15.3); it is not `Sync`, and it holds no socket, no
//! pool and no ledger handle. What a run needs it names on a port and looks up
//! in [`SilkCx::runtime`] (§5).
//!
//! ## The one sync→async bridge
//!
//! Every manager a kind reaches is an actor (§4.2), so every call it makes is
//! `async` — and `compute` is not. [`SilkCx::wait`] is the seam's whole answer:
//! one place that spawns a future on the runtime and waits for it with a bound,
//! safe on any thread and reporting one sentence when the context is detached.
//! A kind with its own `block_on` panics from a runtime thread; a kind with its
//! own channel is a second timeout policy. Both were tried in M-S9a and both are
//! gone.

use std::collections::BTreeMap;
use std::future::Future;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use silk_runtime::SilkRuntime;

use crate::kinds::talk::{SharedTalk, TalkEdit};
use crate::ports::PortError;

/// One node kind's logic.
///
/// Every method but [`compute`](SilkKernel::compute) has a default, so a pure
/// declaration with no state of its own implements one function.
pub trait SilkKernel: Send {
    /// The kind's `weave-declaration-2` declaration (§15.1, R3). An associated
    /// function rather than a method: a declaration describes the kind, not this
    /// instance, and Weave registers it once.
    fn declaration() -> Value
    where
        Self: Sized;

    /// Compute one evaluation: the node's `compute(inputs, ctx)`.
    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError>;

    /// Compute, or hand the work to a run and name it (§15.3's detached runs).
    ///
    /// The JSON hop for `weave_core::Kernel::compute_or_detach`. The default is
    /// [`compute`](SilkKernel::compute) wrapped in
    /// [`ComputeOutcome::Done`], so a kind that answers in one call — every kind
    /// but the four that can detach — says nothing about detaching at all.
    ///
    /// A kind that detaches returns [`ComputeOutcome::Detached`] **immediately**
    /// and finishes through [`SilkCx::detached_live`] from whatever task it runs
    /// on: returning the token is the promise that the host will hear
    /// [`DetachedLive::finish`](DetachedLive::finish) exactly once, so a run
    /// that cannot start is an `Err` here, never a token that never settles.
    fn compute_or_detach(
        &mut self,
        inputs: &PortValues,
        cx: &mut SilkCx<'_>,
    ) -> Result<ComputeOutcome, NodeError> {
        self.compute(inputs, cx).map(ComputeOutcome::Done)
    }

    /// Cancel the detached run *token* names: `weave_core::Kernel::cancel_detached`.
    ///
    /// A default with nothing in it, because a kind that never detaches has no
    /// token to cancel; a node whose run has already ended is not an error
    /// either, since a cancel and a finish cross on the wire routinely.
    fn cancel_detached(&mut self, _token: &str, _cx: &mut SilkCx<'_>) {}

    /// An exec pulse arrived on *port*: a button on a wire, a `done` signal, a
    /// prompt's `chat` message.
    ///
    /// The JSON hop for the pulse half of `weave_core::Context`: `Continue` is
    /// "the pulse did what it did", and [`ActionOutcome::Reevaluate`] asks for
    /// another evaluation — how a queued prompt becomes a run.
    fn on_pulse(
        &mut self,
        _port: &str,
        _payload: &Value,
        _cx: &mut SilkCx<'_>,
    ) -> Result<ActionOutcome, NodeError> {
        Ok(ActionOutcome::Continue)
    }

    /// The state this instance keeps between evaluations, saved as
    /// `logic_state`. `Null` for a kind that keeps none.
    fn get_state(&self) -> Value {
        Value::Null
    }

    /// Restore what [`get_state`](SilkKernel::get_state) wrote.
    fn set_state(&mut self, _state: &Value) {}

    /// The node's conversations, for an agent kind: the same ones for the
    /// kernel's whole life, so the panel reads them while a compute holds it.
    fn talk(&self) -> Option<SharedTalk> {
        None
    }

    /// Bring a saved conversation's ledger turns and row ids into the shared
    /// talk before the panel reads or edits it. Kinds without that restore do
    /// nothing.
    fn restore_talk(&mut self, _cx: &mut SilkCx<'_>) -> Result<(), NodeError> {
        Ok(())
    }

    /// Change the conversations; the answer is the text for the composer.
    /// Only called while no run is live.
    fn edit_talk(&mut self, _edit: &TalkEdit, _cx: &mut SilkCx<'_>) -> Result<Option<String>, NodeError> {
        Err(NodeError::new("this node has no conversations to edit"))
    }

    /// Run a control's action (`Action` role): a button, a menu item.
    fn on_action(&mut self, _action: &str, _cx: &mut SilkCx<'_>) -> Result<ActionOutcome, NodeError> {
        Ok(ActionOutcome::Continue)
    }

    /// What decides a dynamic node's shape (§15.1 row 22: the fallback node's
    /// `×N` inputs), or `None` for a static one.
    ///
    /// The JSON hop for `weave_core::node::Hooks::facts`: small, JSON-able, and
    /// compared on every check, so a change — and only a change — reshapes the
    /// node.
    fn facts(&self, _inputs: &PortValues) -> Option<Value> {
        None
    }

    /// The node's whole shape for *facts*, or `None` for a static one.
    ///
    /// The JSON hop for `weave_core::node::Hooks::shape`: a pure function of the
    /// facts (never of the ports, or a shape that adds a port would change the
    /// facts that produced it and reshape for ever), applied by the engine.
    fn shape(&self, _facts: &Value) -> Option<SilkShape> {
        None
    }
}

/// One port of a dynamic shape: what `weave_core::node::PortSpec` carries.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PortShape {
    /// The port's name, as a wire and a saved graph spell it.
    pub name: String,
    /// The port type name (`model_handle`, `filepath`, `any`).
    pub datatype: String,
}

impl PortShape {
    /// One port.
    pub fn new(name: impl Into<String>, datatype: impl Into<String>) -> Self {
        PortShape { name: name.into(), datatype: datatype.into() }
    }
}

/// A dynamic node's whole shape for one set of facts (§15.1 row 22, R6).
///
/// The JSON-hop form of `weave_core::node::Shape`: `inputs` and `outputs` are
/// ports ([`PortShape`]), and `controls` are the declaration's own parameter
/// maps — a control is already JSON on this side of the boundary, so it is
/// carried as it is. `weave-silk` turns this into a `Shape` one for one; nothing
/// here knows what a `NodeSpec` is.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SilkShape {
    pub inputs: Vec<PortShape>,
    pub outputs: Vec<PortShape>,
    /// The parameters, as the declaration spells them (`kind`, `name`, `role`,
    /// `default`).
    pub controls: Vec<Value>,
}

impl SilkShape {
    /// A shape with no ports and no controls.
    pub fn new() -> Self {
        Self::default()
    }

    /// This shape plus one input port.
    #[must_use]
    pub fn input(mut self, name: impl Into<String>, datatype: impl Into<String>) -> Self {
        self.inputs.push(PortShape::new(name, datatype));
        self
    }

    /// This shape plus one output port.
    #[must_use]
    pub fn output(mut self, name: impl Into<String>, datatype: impl Into<String>) -> Self {
        self.outputs.push(PortShape::new(name, datatype));
        self
    }

    /// A shape whose inputs, outputs and controls are a declaration's, in its
    /// order: what a kind that never reshapes would report, and the base a
    /// dynamic kind grows from.
    pub fn from_declaration(declaration: &Value) -> Self {
        let ports = |field: &str| -> Vec<PortShape> {
            declaration
                .get("ports")
                .and_then(|ports| ports.get(field))
                .and_then(Value::as_array)
                .map(|rows| {
                    rows.iter()
                        .filter_map(|row| {
                            Some(PortShape::new(
                                row.get("name").and_then(Value::as_str)?,
                                row.get("type").and_then(Value::as_str).unwrap_or("any"),
                            ))
                        })
                        .collect()
                })
                .unwrap_or_default()
        };
        SilkShape {
            inputs: ports("inputs"),
            outputs: ports("outputs"),
            controls: declaration.get("controls").and_then(Value::as_array).cloned().unwrap_or_default(),
        }
    }

    /// The shape as the JSON a graph blob or a test carries.
    pub fn to_value(&self) -> Value {
        serde_json::to_value(self).unwrap_or(Value::Null)
    }

    /// Every input's name, in order.
    pub fn input_names(&self) -> Vec<&str> {
        self.inputs.iter().map(|port| port.name.as_str()).collect()
    }

    /// Every output's name, in order.
    pub fn output_names(&self) -> Vec<&str> {
        self.outputs.iter().map(|port| port.name.as_str()).collect()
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

/// One evaluation's answer: it is over, or it is running elsewhere.
///
/// The JSON-hop form of `weave_core::KernelOutput` (§15.3, §17.3): `Done` is a
/// node that answered in `compute`, and `Detached { token }` is a node that
/// handed its work to a run and named it. `weave-silk` maps this to
/// `KernelOutput::Map` and `KernelOutput::Detached` one for one, which is why
/// the token is a `String` here and a `RunId` on the run.
///
/// A kernel that never detaches keeps the default
/// [`SilkKernel::compute_or_detach`], which wraps [`SilkKernel::compute`]: the
/// forty-eight kinds that answered in a `compute` need no change at all.
#[derive(Clone, Debug, PartialEq)]
pub enum ComputeOutcome {
    /// The node answered now.
    Done(Outputs),
    /// The node started a run and named it.
    Detached {
        /// The token [`SilkKernel::cancel_detached`] is called with.
        token: String,
    },
}

impl From<Outputs> for ComputeOutcome {
    fn from(outputs: Outputs) -> Self {
        ComputeOutcome::Done(outputs)
    }
}

/// How a detached run ended: the JSON-hop form of
/// `weave_core::DetachedOutcome`.
///
/// The four things a run leaves behind, kept apart because the host applies
/// them differently: `outputs` become the node's port values, `pulses` fire
/// each port's pulse (the agent's `done`), `displays` set display controls (the
/// status line), and `state` is written as `logic_state` — a run that kept a
/// conversation hands back the conversation, and the node that started it from
/// a different thread does not have to guess.
#[derive(Clone, Debug, PartialEq)]
pub enum DetachedOutcome {
    /// The run finished. Whether it finished *well* is in `outputs`: a run that
    /// was stopped or refused is still a run that ended, and its own ports say
    /// so (§6.2's `RunOutcome`, which the kernel puts on `events`).
    Complete {
        outputs: Outputs,
        /// `(port, value)` for each pulse, in the order they fired.
        pulses: Vec<(String, Value)>,
        /// `(control, value)` for each display control, last one winning.
        displays: Vec<(String, Value)>,
        /// The node's `logic_state` as the run left it.
        state: Option<Value>,
    },
    /// The run failed before it produced anything: one sentence, as
    /// `weave_core::DetachedOutcome::Failed`.
    Failed {
        /// What went wrong, in a sentence a person on the canvas can act on.
        message: String,
    },
}

impl DetachedOutcome {
    /// A finished run with *outputs* and nothing else.
    pub fn done(outputs: Outputs) -> Self {
        DetachedOutcome::Complete { outputs, pulses: Vec::new(), displays: Vec::new(), state: None }
    }

    /// A run that failed with *error*.
    pub fn failed(error: &NodeError) -> Self {
        DetachedOutcome::Failed { message: error.message.clone() }
    }

    /// The kind's name for what happened: `complete` or `failed`.
    pub fn kind(&self) -> &'static str {
        match self {
            DetachedOutcome::Complete { .. } => "complete",
            DetachedOutcome::Failed { .. } => "failed",
        }
    }
}

/// What a **detached** run may do while it runs: the same four effects as
/// [`LiveSink`], plus [`finish`](DetachedLive::finish), and `&self` rather than
/// `&mut self` because the sink outlives the `compute` that returned the token.
///
/// The JSON-hop form of `weave_core::LiveHandle` (§15.3): a run forwards its
/// events from whatever task it is on, and the host turns each one into a
/// `LiveFrame` or its terminal `DetachedOutcome`. Every method answers whether
/// the host is still listening — `false` asks the run to stop, as
/// `LiveHandle::display` does, because a node that has gone away has nobody
/// left to show anything to.
pub trait DetachedLive: Send + Sync + 'static {
    /// Show *value* under *name*: a display control, a decision strip.
    fn display(&self, name: &str, value: Value) -> bool;
    /// Append *value* to output port *port*'s stream.
    fn stream(&self, port: &str, value: Value) -> bool;
    /// Report *percent* done (0–100), with an optional message.
    fn progress(&self, percent: f64, message: Option<&str>) -> bool;
    /// Fire *port*'s pulse with *value*.
    fn pulse(&self, port: &str, value: Value) -> bool;
    /// Hand the run's whole ending to the host. Called once; **not**
    /// [`SilkKernel::compute`]'s `pulse("done")`, which is a port pulse that
    /// travels on a wire.
    fn finish(&self, outcome: DetachedOutcome) -> bool;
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

/// At most this many characters of a node's display title are kept for relay
/// labels. Display text only: never a key, saved state or dirty flag.
pub const MAX_NODE_TITLE_CHARS: usize = 120;

/// Clean a host-supplied node title for a relay label: line breaks and
/// control characters never survive, whitespace is collapsed and trimmed, and
/// the result is bounded. Blank titles give `None` so callers fall back to the
/// agent's own name.
pub fn clean_title(raw: &str) -> Option<String> {
    let mut out = String::new();
    let mut space = false;
    for ch in raw.chars() {
        if ch.is_control() || ch.is_whitespace() {
            space = !out.is_empty();
            continue;
        }
        if space {
            out.push(' ');
            space = false;
        }
        out.push(ch);
        if out.chars().count() >= MAX_NODE_TITLE_CHARS {
            break;
        }
    }
    let trimmed = out.trim_end();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

/// The context one `compute` gets: the process's runtime, the node's uid, and
/// the sink to show things on.
pub struct SilkCx<'a> {
    runtime: Option<&'a Arc<SilkRuntime>>,
    node_uid: &'a str,
    live: &'a mut dyn LiveSink,
    /// The sink a **detached** run forwards to, when the host asked for one.
    /// `None` is a plain synchronous evaluation: a kind that answers in
    /// `compute` never looks at it.
    detached_live: Option<Arc<dyn DetachedLive>>,
    /// Set when somebody stops the node: ends every [`wait`](SilkCx::wait).
    stop: Option<Arc<AtomicBool>>,
    /// The node's display title from the host, cleaned and bounded. Used only
    /// to name who asks in a relay chain; never a key or saved state.
    title: Option<String>,
}

impl<'a> SilkCx<'a> {
    /// The context a node in a running app gets: §15.2's three fields.
    pub fn new(runtime: &'a Arc<SilkRuntime>, node_uid: &'a str, live: &'a mut dyn LiveSink) -> Self {
        Self { runtime: Some(runtime), node_uid, live, detached_live: None, stop: None, title: None }
    }

    /// The context a kind that holds no resource needs: no runtime attached.
    ///
    /// §5 is why this exists: a port value *names* the runtime resource it
    /// wants, and a kind with none (`silk.task` reads a directory) must not
    /// force a `SilkRuntime` — or its pools and ledgers — into existence in
    /// order to be tested or run in a CLI that has none.
    pub fn detached(node_uid: &'a str, live: &'a mut dyn LiveSink) -> Self {
        Self { runtime: None, node_uid, live, detached_live: None, stop: None, title: None }
    }

    /// This context plus the node's display title (already cleaned).
    #[must_use]
    pub fn with_title(mut self, title: Option<String>) -> Self {
        self.title = title.and_then(|title| clean_title(&title));
        self
    }

    /// The node's display title, when the host gave one.
    pub fn title(&self) -> Option<&str> {
        self.title.as_deref()
    }

    /// This context plus the sink a detached run forwards to (`weave-silk` sets
    /// it when the host will keep a `LiveHandle` for the node).
    #[must_use]
    pub fn with_detached_live(mut self, live: Arc<dyn DetachedLive>) -> Self {
        self.detached_live = Some(live);
        self
    }

    /// This context plus the flag that stops it: once set, a
    /// [`wait`](SilkCx::wait) gives up, and what it waited for is dropped.
    #[must_use]
    pub fn with_stop(mut self, stop: Arc<AtomicBool>) -> Self {
        self.stop = Some(stop);
        self
    }

    /// The detached sink, when this evaluation may detach.
    pub fn detached_live(&self) -> Option<Arc<dyn DetachedLive>> {
        self.detached_live.clone()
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

    /// The runtime this context holds, as the `Arc` itself, for the future a
    /// [`wait`](SilkCx::wait) sends to it: an async block that outlives the
    /// call has to own the runtime, not borrow one of its managers.
    pub fn runtime_arc(&self) -> Option<&'a Arc<SilkRuntime>> {
        self.runtime
    }

    /// Wait for one async runtime call, from a synchronous `compute`.
    ///
    /// Every manager on [`SilkCx::runtime`] is an actor (§4.2): its calls are
    /// `async`, and `SilkKernel::compute` is not. This is the seam's one answer
    /// to that — `spawn` the future on the runtime's own handle, hand the answer
    /// back over a standard channel, and wait for it with a bound:
    ///
    /// * **safe on any thread.** Nothing here is `block_on`, so a node worker
    ///   that happens to sit on a runtime thread cannot panic on a nested
    ///   runtime (the failure the deleted `plan_store`/`mcp_server` bridges had),
    ///   and no runtime thread is held while the node waits. A thread that
    ///   belongs to a **multi-thread** runtime waits under
    ///   [`tokio::task::block_in_place`], so the runtime keeps its other workers
    ///   busy; a `current_thread` runtime has no worker to hand over to and
    ///   panics if asked, so its thread waits plainly (`#[tokio::test]`'s
    ///   default flavour is exactly that);
    /// * **bounded.** `timeout` is the wait's ceiling, not the call's: a wedged
    ///   actor becomes an error naming *what* was asked, never a hung node. The
    ///   task this call started is aborted, so a wedged future cannot outlive
    ///   the node; an actor the runtime already owns is not the caller's to
    ///   cancel;
    /// * **one detached message.** A context with no runtime says
    ///   `<what> needs Silk's runtime and this node was computed without one`,
    ///   which is the sentence §5's boundary has always used.
    ///
    /// *what* names the call in both errors, so a person reading either one
    /// knows which of the node's services did not answer: `"a llama-server
    /// pool"`, `"reading a plan"`. A timeout says `<what> did not answer within
    /// <n>s`; a task that stopped without sending — it panicked, or the runtime
    /// dropped it — says so instead, because that is not a slow answer.
    pub fn wait<F, T>(&self, what: &str, timeout: Duration, future: F) -> Result<T, NodeError>
    where
        F: Future<Output = T> + Send + 'static,
        T: Send + 'static,
    {
        let Some(runtime) = self.runtime else {
            return Err(detached_error(what));
        };
        let (tx, rx) = std::sync::mpsc::channel();
        let handle = runtime.handle().spawn(async move {
            // A closed receiver is the timeout's doing, not an error to report.
            let _ = tx.send(future.await);
        });
        // `block_in_place` is what tells a multi-thread runtime to replace the
        // worker this thread occupies; asking a `current_thread` runtime is a
        // panic, and asking outside a runtime at all is another, so both wait
        // the plain way.
        let is_multi_thread = tokio::runtime::Handle::try_current()
            .is_ok_and(|current| current.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread);
        let received = if is_multi_thread {
            tokio::task::block_in_place(|| self.receive(&rx, timeout))
        } else {
            self.receive(&rx, timeout)
        };
        received.map_err(|error| match error {
            std::sync::mpsc::RecvTimeoutError::Timeout if self.stopped() => {
                handle.abort();
                NodeError::new(format!("{what} was stopped"))
            }
            std::sync::mpsc::RecvTimeoutError::Timeout => {
                // Nothing is waiting for the answer any more, so the task that
                // would produce it is cancelled rather than left to finish.
                handle.abort();
                NodeError::new(format!("{what} did not answer within {}s", timeout.as_secs_f64()))
            }
            std::sync::mpsc::RecvTimeoutError::Disconnected => {
                NodeError::new(format!("{what} stopped before answering (runtime task aborted or panicked)"))
            }
        })
    }

    fn stopped(&self) -> bool {
        self.stop.as_ref().is_some_and(|stop| stop.load(Ordering::Acquire))
    }

    /// `rx.recv_timeout(timeout)`, looking up now and then when the node can
    /// be stopped.
    fn receive<T>(
        &self,
        rx: &std::sync::mpsc::Receiver<T>,
        timeout: Duration,
    ) -> Result<T, std::sync::mpsc::RecvTimeoutError> {
        const LOOK_UP: Duration = Duration::from_millis(50);
        if self.stop.is_none() {
            return rx.recv_timeout(timeout);
        }
        let started = std::time::Instant::now();
        loop {
            let left = timeout.saturating_sub(started.elapsed());
            match rx.recv_timeout(left.min(LOOK_UP)) {
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) if left > LOOK_UP && !self.stopped() => {}
                other => return other,
            }
        }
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

/// §5's boundary, in one sentence: *what* needed the runtime there was none of.
///
/// [`SilkCx::wait`] is the only caller: every async call a kind makes goes
/// through it, so a kind that needs the runtime says so the same way whoever it
/// is.
pub fn detached_error(what: &str) -> NodeError {
    NodeError::new(format!("{what} needs Silk's runtime and this node was computed without one"))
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
    use std::sync::atomic::{AtomicBool, Ordering};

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

    /// A Silk runtime on a temporary root, for the three tests that need a real
    /// `Handle` to spawn on. `environment_only` keeps it off `~/.weave/silk` and
    /// off the network, and every caller shuts it down — and drops the temp
    /// directory after that, so the report's own files are still writable.
    fn runtime() -> (tempfile::TempDir, Arc<SilkRuntime>) {
        let state = tempfile::tempdir().unwrap();
        let config = silk_runtime::RuntimeConfig::at(state.path().join("silk")).environment_only();
        let runtime = SilkRuntime::builder().config(config).build().unwrap();
        (state, runtime)
    }

    #[test]
    fn waiting_without_a_runtime_names_what_needed_one() {
        let mut sink = RecordingSink::new();
        let cx = SilkCx::detached("uid-1", &mut sink);
        let error = cx.wait("a llama-server pool", Duration::from_secs(1), async { 7 }).unwrap_err();
        assert_eq!(
            error.message,
            "a llama-server pool needs Silk's runtime and this node was computed without one"
        );
    }

    #[test]
    fn waiting_hands_the_answer_back_from_the_runtime() {
        let (state, runtime) = runtime();
        let mut sink = RecordingSink::new();
        let cx = SilkCx::new(&runtime, "uid-1", &mut sink);
        let answer = cx.wait("a test answer", Duration::from_secs(5), async { 41 + 1 }).unwrap();
        assert_eq!(answer, 42);
        let text = cx.wait("a test string", Duration::from_secs(5), async { "ok".to_string() }).unwrap();
        assert_eq!(text, "ok");
        // The temp directory outlives the runtime, so the shutdown report has
        // somewhere to be written.
        drop(state);
        let report = runtime.shutdown_blocking().expect("the teardown runs outside a runtime");
        assert!(report.unfinished().is_empty(), "{}", report.describe());
    }

    #[test]
    fn a_future_that_never_settles_is_a_bounded_timeout_that_names_what() {
        let (_state, runtime) = runtime();
        let mut sink = RecordingSink::new();
        let cx = SilkCx::new(&runtime, "uid-1", &mut sink);
        let error =
            cx.wait("a wedged actor", Duration::from_millis(20), std::future::pending::<()>()).unwrap_err();
        assert_eq!(error.message, "a wedged actor did not answer within 0.02s");
        let report = runtime.shutdown_blocking().expect("the teardown runs outside a runtime");
        assert!(report.unfinished().is_empty(), "{}", report.describe());
    }

    /// The reason this bridge exists: `block_on` from a runtime thread panics,
    /// and `recv_timeout` from one does not. The call happens *inside* the
    /// runtime, so a block-on bridge would fail here and nowhere else. Silk's
    /// runtime is multi-thread (`new_multi_thread`), so the wait goes through
    /// `block_in_place` — the flavour that allows it.
    #[test]
    fn waiting_from_inside_a_multi_thread_runtime_does_not_panic() {
        let (_state, runtime) = runtime();
        let mut sink = RecordingSink::new();
        let cx = SilkCx::new(&runtime, "uid-1", &mut sink);
        let answer = runtime
            .handle()
            .block_on(async { cx.wait("a nested answer", Duration::from_secs(30), async { 7 }) });
        assert_eq!(answer.unwrap(), 7);
        let report = runtime.shutdown_blocking().expect("the teardown runs outside a runtime");
        assert!(report.unfinished().is_empty(), "{}", report.describe());
    }

    /// `block_in_place` panics under a `current_thread` runtime — which is what
    /// `#[tokio::test]` builds by default — so the bridge asks the flavour
    /// first and waits the plain way there. The answer still arrives, because
    /// the task is spawned on Silk's own multi-thread runtime.
    #[test]
    fn waiting_inside_a_current_thread_runtime_does_not_panic() {
        let (_state, runtime) = runtime();
        let mut sink = RecordingSink::new();
        let cx = SilkCx::new(&runtime, "uid-1", &mut sink);
        let current = tokio::runtime::Builder::new_current_thread().build().unwrap();
        let answer =
            current.block_on(async { cx.wait("a nested answer", Duration::from_secs(30), async { 7 }) });
        assert_eq!(answer.unwrap(), 7);
        let report = runtime.shutdown_blocking().expect("the teardown runs outside a runtime");
        assert!(report.unfinished().is_empty(), "{}", report.describe());
    }

    /// A timed-out wait cancels the task it started: `abort()` is what keeps a
    /// wedged future from outliving the node that asked. The future sets the
    /// flag when it is dropped, which only the abort can do here.
    #[test]
    fn a_timeout_aborts_the_task_it_started() {
        struct Dropped(Arc<AtomicBool>);

        impl Drop for Dropped {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }

        let (_state, runtime) = runtime();
        let mut sink = RecordingSink::new();
        let cx = SilkCx::new(&runtime, "uid-1", &mut sink);
        let dropped = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&dropped);
        let error = cx
            .wait("a wedged actor", Duration::from_millis(20), async move {
                let _guard = Dropped(flag);
                std::future::pending::<()>().await
            })
            .unwrap_err();
        assert_eq!(error.message, "a wedged actor did not answer within 0.02s");
        // The abort is a request: the runtime drops the future when it next
        // polls the task, so the flag is waited for rather than assumed.
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while !dropped.load(Ordering::SeqCst) && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(dropped.load(Ordering::SeqCst), "the timed-out task was left running");
        let report = runtime.shutdown_blocking().expect("the teardown runs outside a runtime");
        assert!(report.unfinished().is_empty(), "{}", report.describe());
    }

    /// A task that panics drops the sender without answering. That is a
    /// different sentence from a timeout: nothing is slow, the work is gone.
    #[test]
    fn a_task_that_panics_is_stopped_not_timed_out() {
        let (_state, runtime) = runtime();
        let mut sink = RecordingSink::new();
        let cx = SilkCx::new(&runtime, "uid-1", &mut sink);
        let error = cx
            .wait("a broken actor", Duration::from_secs(30), async {
                panic!("the actor went away");
            })
            .unwrap_err();
        assert_eq!(
            error.message,
            "a broken actor stopped before answering (runtime task aborted or panicked)"
        );
        let report = runtime.shutdown_blocking().expect("the teardown runs outside a runtime");
        assert!(report.unfinished().is_empty(), "{}", report.describe());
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
    fn a_title_is_cleaned_bounded_and_never_a_key() {
        assert_eq!(clean_title("  Research\n team  "), Some("Research team".into()));
        assert_eq!(clean_title("One\r\nTwo\tThree\u{0007}Four"), Some("One Two Three Four".into()));
        assert_eq!(clean_title("   \n\t "), None);
        let long = "x".repeat(MAX_NODE_TITLE_CHARS + 50);
        assert_eq!(clean_title(&long).unwrap().chars().count(), MAX_NODE_TITLE_CHARS);
        let mut sink = RecordingSink::new();
        let cx = SilkCx::detached("uid-1", &mut sink).with_title(Some("A\nTitle".into()));
        assert_eq!(cx.title(), Some("A Title"));
        let no_title = SilkCx::detached("uid-1", &mut sink).with_title(Some("\n".into()));
        assert_eq!(no_title.title(), None, "a blank title falls back to the agent name");
    }

    #[test]
    fn a_port_error_becomes_a_node_error() {
        let error = NodeError::from(PortError::new("model_handle", "needs \"backend\""));
        assert_eq!(error.message, "model_handle needs \"backend\"");
    }
}
