// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.graph_invoke` (§20, M-S10): form **D** — a declaration and a kernel.
//!
//! One graph as a step of another: a `.weave` path (or a graph blob's JSON) and
//! an inputs map go in, the target's outputs and a status come out. It is the
//! node that lets a person keep a big canvas in pieces — a document pipeline, a
//! review loop — without copying its nodes into every graph that wants one.
//!
//! ## Two homes, and it says which one it is in
//!
//! * **inside Weave.** `weave-silk` sets [`SilkRuntime::weave`], so the
//!   invocation is a real control call: the target is evaluated by the host that
//!   owns it, with the inputs map as its roots' values, and the answer is what
//!   the graph's own outputs hold.
//! * **standalone.** `silk-cli`, a test, a headless run: there is no Weave to
//!   dispatch to, and this node does not pretend otherwise. It reads and
//!   validates the target — a `.weave` file that is not there is an error, not a
//!   status — and answers `status = "standalone"` with the request it would have
//!   made, so a person reading the outputs sees exactly what was asked for and
//!   why nothing ran.
//!
//! The alternative — silently answering an empty map — is the failure this node
//! exists to avoid: a pipeline whose middle step did nothing looks exactly like
//! a pipeline whose middle step had nothing to do.
//!
//! ## Why the path is checked here
//!
//! A graph that names a target nobody has is a mistake in the graph, and the
//! earliest useful moment to say so is the evaluation, not the host's answer
//! three layers down. The extension rule is the same one the control's `filters`
//! declares (`weave`), so the picker and the kernel cannot disagree.

use std::path::Path;
use std::time::Duration;

use serde_json::{json, Value};

use crate::kernel::{NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::registry::KindEntry;

use super::controls;
use super::parse_declaration;

/// The kind's declaration (`declarations/silk.graph_invoke.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.graph_invoke.json");

/// The target graph, when one is wired.
pub const GRAPH_PORT: &str = "graph";
/// What to hand the target.
pub const INPUTS_PORT: &str = "inputs";
/// The invocation's trigger.
pub const TRIGGER_PORT: &str = "trigger";

/// What the target answered.
pub const OUTPUTS_PORT: &str = "outputs";
/// What happened: `dispatched`, `standalone` or `unsupported`.
pub const STATUS_PORT: &str = "status";

/// The target graph, when no path is wired.
pub const PATH_CONTROL: &str = "graph_path";
/// How long the control call may take.
pub const TIMEOUT_CONTROL: &str = "timeout_s";
/// The display control the sentence goes on.
pub const STATUS_CONTROL: &str = "display_status";

/// The Weave control method that evaluates the open graph.
pub const EVALUATE: &str = "graph.evaluate";

/// The extension a target must have, as the control's `filters` declare it.
pub const EXTENSION: &str = "weave";

/// How long a dispatch waits when nothing says otherwise.
pub const DEFAULT_TIMEOUT_S: i64 = 300;

/// What the wait names when it has to say what did not answer.
pub const DISPATCHING: &str = "a Weave graph evaluation";

/// `dispatched`: a running Weave evaluated the target.
pub const DISPATCHED: &str = "dispatched";
/// `standalone`: there was no Weave to dispatch to.
pub const STANDALONE: &str = "standalone";
/// `unsupported`: a Weave answered, and it does not evaluate graphs.
pub const UNSUPPORTED: &str = "unsupported";
/// `refused`: a Weave answered, and the invocation was a no.
pub const REFUSED: &str = "refused";

/// `silk.graph_invoke`'s registry entry.
pub const ENTRY: KindEntry =
    KindEntry { id: "silk.graph_invoke", declaration: DECLARATION, make: new_kernel };

/// A new `silk.graph_invoke` kernel: what [`KindEntry::make`] hands a node.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(GraphInvokeKernel)
}

/// What the node was asked for.
#[derive(Clone, Debug, PartialEq)]
pub enum Target {
    /// A `.weave` file on disk.
    Path(String),
    /// A graph's own JSON, inline.
    Inline(Value),
}

impl Target {
    /// The target, as the status line names it.
    pub fn label(&self) -> String {
        match self {
            Target::Path(path) => path.clone(),
            Target::Inline(graph) => {
                let nodes = graph.get("nodes").and_then(Value::as_array).map_or(0, Vec::len);
                format!("an inline graph with {nodes} nodes")
            }
        }
    }
}

/// The `silk.graph_invoke` kernel.
#[derive(Debug, Default)]
pub struct GraphInvokeKernel;

impl SilkKernel for GraphInvokeKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let target = target_of(inputs, cx)?;
        let asked = inputs.get(INPUTS_PORT).cloned().unwrap_or_else(|| json!({}));
        if !asked.is_object() {
            return Err(NodeError::new(format!(
                "'inputs' needs a map of port name to value, got {}",
                crate::kernel::kind_of(&asked)
            )));
        }
        if let Target::Path(path) = &target {
            check_file(path, cx)?;
        }

        let Some(runtime) = cx.runtime() else {
            return standalone(&target, &asked, cx);
        };
        let Some(client) = runtime.weave.clone() else {
            return standalone(&target, &asked, cx);
        };
        if !client.has(EVALUATE) {
            let line = format!(
                "This Weave does not list `{EVALUATE}`: it evaluates the graph it has open and \
                 cannot be handed another one."
            );
            cx.display(STATUS_CONTROL, json!(&line));
            return Ok(Outputs::new().with(OUTPUTS_PORT, asked).with(STATUS_PORT, json!(UNSUPPORTED)));
        }

        let seconds = controls::int(inputs, TIMEOUT_CONTROL, DEFAULT_TIMEOUT_S)?.clamp(1, 86_400) as u64;
        let params = json!({
            "graph": match &target {
                Target::Path(path) => json!(path),
                Target::Inline(graph) => graph.clone(),
            },
            "inputs": asked,
        });
        let called = cx.wait(DISPATCHING, Duration::from_secs(seconds), async move {
            let method = EVALUATE.to_string();
            client.call(&method, params).await.map_err(|error| error.to_string())
        })?;
        let answered = match called {
            Ok(value) => value,
            Err(message) => {
                let line = format!("Weave refused the invocation: {message}");
                cx.display(STATUS_CONTROL, json!(&line));
                return Ok(Outputs::new().with(OUTPUTS_PORT, asked).with(STATUS_PORT, json!(REFUSED)));
            }
        };
        let outputs = answers(&answered);
        let line = format!("Dispatched {} to Weave.", target.label());
        cx.display(STATUS_CONTROL, json!(line));
        Ok(Outputs::new().with(OUTPUTS_PORT, outputs).with(STATUS_PORT, json!(DISPATCHED)))
    }
}

/// The target the ports name: the wired path first, then the control, then a
/// graph blob's JSON.
fn target_of(inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Target, NodeError> {
    let wired = inputs.text(GRAPH_PORT)?;
    let configured = controls::text(inputs, PATH_CONTROL, "")?;
    let text = if !wired.is_empty() { wired } else { configured.trim().to_string() };
    if text.is_empty() {
        cx.display(
            STATUS_CONTROL,
            json!("No target: wire a `.weave` file into `graph` or set the path control."),
        );
        return Err(NodeError::new("no graph to invoke: 'graph' and 'graph_path' are both empty"));
    }
    if text.starts_with('{') {
        let graph: Value = serde_json::from_str(&text)
            .map_err(|error| NodeError::new(format!("the inline graph is not JSON: {error}")))?;
        if !graph.is_object() {
            return Err(NodeError::new(format!(
                "the inline graph is {}, not a JSON object",
                crate::kernel::kind_of(&graph)
            )));
        }
        return Ok(Target::Inline(graph));
    }
    Ok(Target::Path(text))
}

/// Refuse a target nobody has, and one that is not a `.weave` file.
fn check_file(path: &str, cx: &mut SilkCx<'_>) -> Result<(), NodeError> {
    let file = Path::new(path);
    if !file.is_file() {
        let line = format!("The graph '{path}' is not there.");
        cx.display(STATUS_CONTROL, json!(&line));
        return Err(NodeError::new(format!("the graph '{path}' is not there")));
    }
    let extension = file.extension().and_then(|extension| extension.to_str()).unwrap_or_default();
    if extension != EXTENSION {
        let line = format!("'{path}' is not a `.weave` file.");
        cx.display(STATUS_CONTROL, json!(&line));
        return Err(NodeError::new(format!("'{path}' is not a `.weave` file")));
    }
    Ok(())
}

/// The standalone answer: the request it would have made, and why it did not.
fn standalone(target: &Target, asked: &Value, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
    let line = format!(
        "Read {} and handed the request back: there is no running Weave here to dispatch it to.",
        target.label()
    );
    cx.display(STATUS_CONTROL, json!(&line));
    let outputs = json!({
        "graph": match target {
            Target::Path(path) => json!(path),
            Target::Inline(graph) => graph.clone(),
        },
        "inputs": asked,
        "message": line,
    });
    Ok(Outputs::new().with(OUTPUTS_PORT, outputs).with(STATUS_PORT, json!(STANDALONE)))
}

/// What the host answered, as the outputs map: its own `outputs` when it says
/// so, else the answer itself.
fn answers(answered: &Value) -> Value {
    match answered.get("outputs") {
        Some(outputs) if outputs.is_object() => outputs.clone(),
        _ => match answered {
            Value::Object(_) => answered.clone(),
            other => json!({"result": other.clone()}),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sinks::RecordingSink;

    #[test]
    fn an_empty_target_is_refused_with_a_sentence() {
        let mut sink = RecordingSink::new();
        let mut cx = SilkCx::detached("uid-graph", &mut sink);
        let error = target_of(&PortValues::new(), &mut cx).unwrap_err();
        assert!(error.message.contains("no graph to invoke"), "{error}");
        assert_eq!(
            sink.last_display(STATUS_CONTROL),
            Some(&json!("No target: wire a `.weave` file into `graph` or set the path control."))
        );
    }

    #[test]
    fn a_path_loses_to_a_wired_target_and_a_blob_is_inline() {
        let mut sink = RecordingSink::new();
        let mut cx = SilkCx::detached("uid-graph", &mut sink);
        let inputs = PortValues::new().with(GRAPH_PORT, "  b.weave  ").with(PATH_CONTROL, "a.weave");
        assert_eq!(target_of(&inputs, &mut cx).unwrap(), Target::Path("b.weave".into()));
        let blob = PortValues::new().with(GRAPH_PORT, json!({"nodes": [{"uid": "n1"}]}).to_string());
        match target_of(&blob, &mut cx).unwrap() {
            Target::Inline(graph) => assert_eq!(graph["nodes"][0]["uid"], "n1"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_standalone_answer_is_the_request_and_a_status() {
        let mut sink = RecordingSink::new();
        let mut cx = SilkCx::detached("uid-graph", &mut sink);
        let outputs = standalone(&Target::Path("a.weave".into()), &json!({"x": 1}), &mut cx).unwrap();
        assert_eq!(outputs.get(STATUS_PORT), Some(&json!(STANDALONE)));
        assert_eq!(outputs.get(OUTPUTS_PORT).unwrap()["graph"], json!("a.weave"));
        assert_eq!(outputs.get(OUTPUTS_PORT).unwrap()["inputs"]["x"], json!(1));
    }

    #[test]
    fn an_answer_may_be_the_hosts_outputs_or_the_answer_itself() {
        assert_eq!(answers(&json!({"outputs": {"a": 1}}))["a"], json!(1));
        assert_eq!(answers(&json!({"a": 1}))["a"], json!(1));
        assert_eq!(answers(&json!(7))["result"], json!(7));
    }
}
