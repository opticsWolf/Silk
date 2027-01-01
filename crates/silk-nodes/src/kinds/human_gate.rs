// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.human_gate` (§20, M-S10): form **D** — a declaration and a kernel.
//!
//! The one place a graph stops on a person on purpose. It raises a real
//! decision in Silk's inbox — the same [`DecisionRegistry`] a tool call's
//! approval goes to (§4.2, D59) — with the title, the question and a preview of
//! the payload, and waits for the answer.
//!
//! ## Why it is a decision and not a dialog
//!
//! Because a graph must be able to run without a window attached: `silk-cli`, a
//! test, an ACP session. The registry is the process's one inbox, so the
//! question is answerable from whichever front end a person has open — the
//! strip on the canvas, the inbox dock, a terminal — and an unanswered one is
//! visible rather than invisible. A node that drew its own dialog would be a
//! gate only inside a GUI.
//!
//! ## Every way of not getting a yes is a no (D36/D38)
//!
//! A timeout, a run that was stopped, a registry that went away, an answering
//! front end that crashed: all of them are `approved = false`. This node adds
//! one: a wait that runs out is a refusal with a sentence, not an error, so the
//! graph reads the same whether a person said no or nobody was there — which is
//! what makes `silk.human_gate` safe to leave in an automated run.
//!
//! ## The payload is passed through, not replaced
//!
//! `value` is the payload exactly as it arrived, on a yes and on a no:
//! [`Decision`] carries a verdict and a reason, not an edited payload, so this
//! node does not invent an editing path. A downstream node that must be edited
//! by a person is a second `silk.human_gate` over the value it would edit.

use std::time::Duration;

use serde_json::{json, Value};
use silk_core::toolbox::{Floor, Risk};
use silk_core::{Decision, DecisionRequest, DecisionScope};

use crate::kernel::{detached_error, NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::registry::KindEntry;

use super::controls;
use super::parse_declaration;

/// The kind's declaration (`declarations/silk.human_gate.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.human_gate.json");

/// What the person is approving.
pub const PAYLOAD_PORT: &str = "payload";
/// The gate's trigger.
pub const TRIGGER_PORT: &str = "trigger";

/// Whether a person said yes.
pub const APPROVED_PORT: &str = "approved";
/// The payload, passed through.
pub const VALUE_PORT: &str = "value";
/// What they said when they said no.
pub const COMMENT_PORT: &str = "comment";

/// The question's title, as the inbox lists it.
pub const TITLE_CONTROL: &str = "title";
/// What the person is asked.
pub const PROMPT_CONTROL: &str = "prompt";
/// How long to wait for an answer.
pub const TIMEOUT_CONTROL: &str = "timeout_s";
/// The one-line status display.
pub const STATUS_CONTROL: &str = "status";

/// The title a gate raises when nobody wrote one.
pub const DEFAULT_TITLE: &str = "Approve this step";

/// How long a gate waits when nothing says otherwise.
pub const DEFAULT_TIMEOUT_S: i64 = 300;

/// The most payload the inbox row previews; the value itself is untouched.
pub const PREVIEW_CHARS: usize = 400;

/// What the wait names when it has to say what did not answer.
pub const ASKING: &str = "a person";

/// What a wait that ran out says it was (D36: a timeout is a deny).
pub const NO_ANSWER: &str = "no answer in time";

/// `silk.human_gate`'s registry entry.
pub const ENTRY: KindEntry = KindEntry { id: "silk.human_gate", declaration: DECLARATION, make: new_kernel };

/// A new `silk.human_gate` kernel: what [`KindEntry::make`] hands a node.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(HumanGateKernel)
}

/// The `silk.human_gate` kernel.
#[derive(Debug, Default)]
pub struct HumanGateKernel;

impl SilkKernel for HumanGateKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let runtime = cx.runtime_arc().ok_or_else(|| detached_error(ASKING))?.clone();
        let payload = inputs.get(PAYLOAD_PORT).cloned().unwrap_or(Value::Null);
        // An empty text is a node above that has not run yet, not something to
        // put before a person. (No payload at all is a plain question.)
        if payload.as_str().is_some_and(|text| text.trim().is_empty()) {
            cx.display(STATUS_CONTROL, json!(NOTHING_YET));
            return Ok(Outputs::new()
                .with(APPROVED_PORT, json!(false))
                .with(VALUE_PORT, payload)
                .with(COMMENT_PORT, json!("")));
        }
        let title = controls::text(inputs, TITLE_CONTROL, DEFAULT_TITLE)?;
        let title =
            if title.trim().is_empty() { DEFAULT_TITLE.to_string() } else { title.trim().to_string() };
        let asked = controls::text(inputs, PROMPT_CONTROL, "")?;
        let seconds = controls::int(inputs, TIMEOUT_CONTROL, DEFAULT_TIMEOUT_S)?.clamp(1, 86_400) as u64;

        let request = DecisionRequest {
            id: DecisionScope::next_id(),
            // A graph has no run id of its own: the node that asked is what the
            // inbox row can point at, so that is what it carries.
            run_id: cx.node_uid().to_string(),
            chain: Vec::new(),
            tool: format!("human_gate: {title}"),
            call_id: String::new(),
            args_preview: preview(&payload),
            // The row is about acting outside this machine — publishing,
            // sending, paying — because that is what a human gate is put in
            // front of. It is a label for the inbox row, not a policy: this
            // node asks whoever reads it, and no grant answers for them.
            floor: Floor::External,
            risk: Risk::from_floor(Floor::External),
            reason: if asked.trim().is_empty() { title.clone() } else { asked.trim().to_string() },
        };
        let ticket = runtime.decisions.open(request);
        // The ticket's own wait is what times out, so the deny happens where
        // D36 says it does; the bridge's ceiling is the backstop behind it.
        let decision = cx.wait(ASKING, Duration::from_secs(seconds + 30), async move {
            tokio::time::timeout(Duration::from_secs(seconds), ticket.wait())
                .await
                .unwrap_or_else(|_| Decision::deny(NO_ANSWER))
        })?;

        let approved = decision.approved();
        let comment = decision.reason();
        let line = if approved {
            format!("Approved: {title}")
        } else if comment.is_empty() {
            format!("Refused: {title}")
        } else {
            format!("Refused ({comment}): {title}")
        };
        cx.display(STATUS_CONTROL, json!(line));
        Ok(Outputs::new()
            .with(APPROVED_PORT, json!(approved))
            .with(VALUE_PORT, payload)
            .with(COMMENT_PORT, json!(comment)))
    }
}

/// The status while the payload is an empty text.
pub const NOTHING_YET: &str = "Nothing to approve yet.";

/// The inbox row's preview of *payload*: its JSON, cut at
/// [`PREVIEW_CHARS`] characters so a big document is one row and not a stall.
pub fn preview(payload: &Value) -> String {
    let text = match payload {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    };
    if text.chars().count() <= PREVIEW_CHARS {
        return text;
    }
    let kept: String = text.chars().take(PREVIEW_CHARS).collect();
    format!("{kept}… ({} characters)", text.chars().count())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_short_payload_is_its_own_preview() {
        assert_eq!(preview(&json!({"a": 1})), "{\"a\":1}");
        assert_eq!(preview(&json!("hello")), "hello");
        assert_eq!(preview(&Value::Null), "null");
    }

    #[test]
    fn a_long_payload_is_cut_and_says_how_long_it_was() {
        let long = "x".repeat(PREVIEW_CHARS + 10);
        let preview = preview(&json!(long));
        assert!(preview.starts_with(&"x".repeat(PREVIEW_CHARS)), "{preview}");
        assert!(preview.ends_with(&format!("({} characters)", PREVIEW_CHARS + 10)), "{preview}");
    }
}
