// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.prompt` (§15.1 row 4): `SilkPromptNode`, form **R** — a declaration, a
//! kernel, and the one control row a renderer draws.
//!
//! The chat box for an agent: type, press Enter, and the agent runs on what was
//! typed. It is a node rather than a box on the agent so that one input can drive
//! whatever it is wired to — an Agent, an Orchestrator, the next step of a
//! network — and so the agent stays a small row of controls.
//!
//! ## One wire, three meanings
//!
//! `chat` is an exec output and carries all three of Send, Stop and New chat,
//! told apart by the pulse's payload (`functions/run_control.py`'s shape, kept):
//!
//! | intent | payload |
//! |---|---|
//! | a message | the text (queued), or `{"text", "mode"}` for a steer or an interrupt |
//! | Stop | `{"action": "stop", "force": bool}` |
//! | New chat | `{"action": "clear"}` |
//!
//! The message rides the pulse, so no data wire is needed, and a message sent
//! while the agent is busy is queued for the next run instead of stopping it — a
//! changed *data* input would stop a running node. `prompt` still carries the last
//! sent message for anything else that wants it (a log, a file); wiring it into
//! the agent's `user_prompt` as well works when idle, but a send during a run then
//! stops that run. That is Python's sentence and it is still true here.
//!
//! ## Stop is press-twice
//!
//! The first press asks the agent to stop after its current action and offers
//! Force stop for [`FORCE_WINDOW`]; a second press inside that window cuts the
//! action now. The prompt cannot see the agent's run, so the escalation is
//! *remembered here* and stated on the wire — the agent escalates a second stop by
//! itself too, and the two agree.
//!
//! ## State
//!
//! `{sent, history, draft}`: what was last sent, what came before (for the box's
//! own up/down history), and what is in the box now. V6 nested the same three
//! under `silk_prompt` beside a widget-layer state map; [`migrate::migrate_logic_state`]
//! unwraps that, so a graph saved by Python opens with its history.
//!
//! The three buttons are `action` controls, not widgets: a `weave-declaration-2`
//! form draws a button from a declaration and calls `on_action`, which is why no
//! control in this crate carries a `widget_class` any more.

use std::time::{Duration, Instant};

use serde_json::{json, Value};

use crate::kernel::{kind_of, ActionOutcome, NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::registry::KindEntry;

use super::parse_declaration;

/// The kind's declaration (`declarations/silk.prompt.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.prompt.json");

/// The one exec output: messages, Stop and New chat all travel on it.
pub const CHAT_PORT: &str = "chat";

/// The text output: the last message sent.
pub const PROMPT_PORT: &str = "prompt";

/// Sent messages kept for the box's history, oldest dropped first (Python's
/// `HISTORY_MAX`).
pub const HISTORY_MAX: usize = 50;

/// How long after a Stop the button offers Force stop (Python's
/// `FORCE_WINDOW_MS`, as a `Duration`).
pub const FORCE_WINDOW: Duration = Duration::from_secs(8);

/// Send the message for the *next* run (Enter).
pub const MODE_QUEUE: &str = "queue";
/// Join the running turn at its next step (Ctrl+Enter).
pub const MODE_STEER: &str = "steer";
/// Cut the current action and carry on with the message (Ctrl+Shift+Enter).
pub const MODE_INTERRUPT: &str = "interrupt";

/// The action a chat pulse carries when it is a Stop.
pub const ACTION_STOP: &str = "stop";
/// The action a chat pulse carries when it is a New chat.
pub const ACTION_CLEAR: &str = "clear";

/// `silk.prompt`'s registry entry.
pub const ENTRY: KindEntry = KindEntry { id: "silk.prompt", declaration: DECLARATION, make: new_kernel };

/// A new `silk.prompt` kernel: what [`KindEntry::make`] hands a node.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(PromptKernel::default())
}

/// The payload a message pulse carries: the text alone when it is queued, and
/// `{"text", "mode"}` when it steers or interrupts (Python's `send`).
pub fn message_payload(text: &str, mode: &str) -> Value {
    if mode == MODE_QUEUE {
        json!(text)
    } else {
        json!({"text": text, "mode": mode})
    }
}

/// The payload a Stop pulse carries.
pub fn stop_payload(force: bool) -> Value {
    json!({"action": ACTION_STOP, "force": force})
}

/// The payload a New chat pulse carries.
pub fn clear_payload() -> Value {
    json!({"action": ACTION_CLEAR})
}

/// The kernel: what was sent, what came before, what is in the box.
#[derive(Debug, Default)]
pub struct PromptKernel {
    sent: String,
    history: Vec<String>,
    draft: String,
    /// When the last *soft* Stop went out, for the press-twice window. `None`
    /// while the button is not offering Force stop.
    soft_stop_at: Option<Instant>,
}

impl PromptKernel {
    /// A kernel with nothing sent and an empty box.
    pub fn new() -> Self {
        Self::default()
    }

    /// The last message sent (the `prompt` output).
    pub fn sent(&self) -> &str {
        &self.sent
    }

    /// Every message sent, oldest first, capped at [`HISTORY_MAX`].
    pub fn history(&self) -> &[String] {
        &self.history
    }

    /// What is in the box.
    pub fn draft(&self) -> &str {
        &self.draft
    }

    /// Put *text* in the box without sending it (the Ctrl+Up / Ctrl+Down browse).
    pub fn set_draft(&mut self, text: &str) {
        self.draft = text.to_string();
    }

    /// Send what *text* holds, in *mode*.
    ///
    /// An empty box sends nothing and answers [`ActionOutcome::Continue`]: a
    /// click on Send with nothing typed is not a run. A send otherwise records the
    /// message, empties the box, resets the Stop escalation — the conversation
    /// moved on, so a stale Force stop has nothing left to cut — and fires the
    /// pulse. [`ActionOutcome::Reevaluate`] is what turns the pulse into the
    /// agent's run: the node's own `prompt` output changed.
    pub fn send(&mut self, text: &str, mode: &str, cx: &mut SilkCx<'_>) -> ActionOutcome {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return ActionOutcome::Continue;
        }
        self.sent = trimmed.to_string();
        // The same message twice in a row is one entry: pressing Send twice on a
        // resend would otherwise fill the history with one thing.
        if self.history.last().map(String::as_str) != Some(trimmed) {
            self.history.push(trimmed.to_string());
            if self.history.len() > HISTORY_MAX {
                self.history.drain(..self.history.len() - HISTORY_MAX);
            }
        }
        self.draft.clear();
        self.soft_stop_at = None;
        cx.pulse(CHAT_PORT, message_payload(trimmed, mode));
        ActionOutcome::Reevaluate
    }

    /// Stop: after the current action, or — a second press inside
    /// [`FORCE_WINDOW`], or *force* outright — now.
    pub fn stop(&mut self, force: bool, cx: &mut SilkCx<'_>) {
        let escalate = force || self.soft_stop_at.is_some_and(|at| at.elapsed() <= FORCE_WINDOW);
        if escalate {
            self.soft_stop_at = None;
        } else {
            self.soft_stop_at = Some(Instant::now());
        }
        cx.pulse(CHAT_PORT, stop_payload(escalate));
    }

    /// Force stop right now: the menu item, not the button.
    pub fn force_stop(&mut self, cx: &mut SilkCx<'_>) {
        self.stop(true, cx);
    }

    /// New chat: the agent forgets the conversation, and anything a Stop was
    /// waiting to cut is gone with it.
    pub fn new_chat(&mut self, cx: &mut SilkCx<'_>) {
        self.soft_stop_at = None;
        cx.pulse(CHAT_PORT, clear_payload());
    }

    /// Whether the button is currently offering Force stop.
    pub fn force_offered(&self) -> bool {
        self.soft_stop_at.is_some_and(|at| at.elapsed() <= FORCE_WINDOW)
    }

    /// The three buttons by the names V6 gave them, plus the words a menu may use.
    fn action_of(action: &str) -> Option<&'static str> {
        match action {
            "btn_send" | "send" => Some("send"),
            "btn_stop" | "stop" => Some("stop"),
            "btn_new" | "clear" | "new_chat" => Some("new"),
            _ => None,
        }
    }
}

impl SilkKernel for PromptKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, _inputs: &PortValues, _cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        Ok(Outputs::new().with(PROMPT_PORT, json!(self.sent)))
    }

    /// Send uses the box's own draft, as the button does: the renderer's text is
    /// the kernel's state, so a click and a keystroke are the same send.
    fn on_action(&mut self, action: &str, cx: &mut SilkCx<'_>) -> Result<ActionOutcome, NodeError> {
        match Self::action_of(action) {
            Some("send") => {
                let draft = self.draft.clone();
                Ok(self.send(&draft, MODE_QUEUE, cx))
            }
            Some("stop") => {
                self.stop(false, cx);
                Ok(ActionOutcome::Continue)
            }
            Some("new") => {
                self.new_chat(cx);
                Ok(ActionOutcome::Continue)
            }
            // A control this kind does not have: nothing happened, and saying so
            // would fail a node over a button it never drew.
            _ => Ok(ActionOutcome::Continue),
        }
    }

    fn get_state(&self) -> Value {
        logic_state(&self.sent, &self.history, &self.draft)
    }

    /// Restores both spellings: this kind's own `{sent, history, draft}` and the
    /// V6 wrapper `{silk_prompt: {...}}`.
    fn set_state(&mut self, state: &Value) {
        let restored = logic_state_of(state);
        self.sent = restored.get("sent").and_then(Value::as_str).unwrap_or_default().to_string();
        self.history = restored
            .get("history")
            .and_then(Value::as_array)
            .map(|turns| turns.iter().filter_map(Value::as_str).map(str::to_string).collect())
            .unwrap_or_default();
        self.draft = restored.get("draft").and_then(Value::as_str).unwrap_or_default().to_string();
        // A restored node has not pressed Stop: the escalation is this run's.
        self.soft_stop_at = None;
    }
}

/// This kind's logic state: `{sent, history, draft}`.
///
/// The history keeps the newest [`HISTORY_MAX`] entries and drops blanks, as
/// Python's `restore_state` did: a box from a long session would otherwise grow
/// without bound, and an empty line was never a message.
fn logic_state(sent: &str, history: &[String], draft: &str) -> Value {
    let mut kept: Vec<&str> =
        history.iter().map(String::as_str).filter(|text| !text.trim().is_empty()).collect();
    if kept.len() > HISTORY_MAX {
        kept.drain(..kept.len() - HISTORY_MAX);
    }
    json!({"sent": sent, "history": kept, "draft": draft})
}

/// V6's `state.silk_prompt` (or this kind's own shape) as this kind's state.
///
/// Python wrote `{sent, history, draft}` under one key, because it also kept a
/// widget-layer state map beside it. Here the three *are* the state, so this
/// unwraps the wrapper — and accepts a state that is already the native shape,
/// which is what a restore after the first save hands back.
fn logic_state_of(state: &Value) -> Value {
    let saved = state.get("silk_prompt").unwrap_or(state);
    let text =
        |key: &str| -> String { saved.get(key).and_then(Value::as_str).unwrap_or_default().to_string() };
    let history: Vec<String> = saved
        .get("history")
        .and_then(Value::as_array)
        .map(|turns| turns.iter().filter_map(Value::as_str).map(str::to_string).collect())
        .unwrap_or_default();
    logic_state(&text("sent"), &history, &text("draft"))
}

/// The payload's own reading, for a test and for `silk.agent`'s side of the wire:
/// the mode *payload* asks for, `queue` when it asks for nothing.
pub fn mode_of(payload: &Value) -> String {
    payload.get("mode").and_then(Value::as_str).unwrap_or(MODE_QUEUE).to_string()
}

/// The text *payload* carries, when it carries a message rather than an action.
///
/// `None` for an action (`{"action": …}`), a blank string, or a value that is
/// not text: a Stop is not a message.
pub fn text_of(payload: &Value) -> Result<Option<String>, NodeError> {
    if payload.get("action").is_some() {
        return Ok(None);
    }
    let text = match payload {
        Value::Null | Value::Bool(_) => return Ok(None),
        Value::String(text) => text.clone(),
        Value::Object(_) => match payload.get("text") {
            None | Some(Value::Null) => return Ok(None),
            Some(Value::String(text)) => text.clone(),
            Some(other) => {
                return Err(NodeError::new(format!(
                    "a message's 'text' must be text, got {}",
                    kind_of(other)
                )))
            }
        },
        other => return Err(NodeError::new(format!("a message must be text, got {}", kind_of(other)))),
    };
    let trimmed = text.trim().to_string();
    Ok((!trimmed.is_empty()).then_some(trimmed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sinks::RecordingSink;

    fn pulses(
        kernel: &mut PromptKernel,
        actions: impl FnOnce(&mut PromptKernel, &mut SilkCx<'_>),
    ) -> Vec<Value> {
        let mut sink = RecordingSink::new();
        {
            let mut cx = SilkCx::detached("uid-prompt", &mut sink);
            actions(kernel, &mut cx);
        }
        sink.frames()
            .iter()
            .filter_map(|frame| match frame {
                crate::sinks::Frame::Pulse { port, value } if port == CHAT_PORT => Some(value.clone()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn a_queued_message_is_the_text_alone_and_empties_the_box() {
        let mut kernel = PromptKernel::new();
        kernel.set_draft("  what is silk?  ");
        let fired = pulses(&mut kernel, |kernel, cx| {
            let draft = kernel.draft().to_string();
            assert_eq!(kernel.send(&draft, MODE_QUEUE, cx), ActionOutcome::Reevaluate);
        });
        assert_eq!(fired, [json!("what is silk?")]);
        assert_eq!(kernel.sent(), "what is silk?");
        assert_eq!(kernel.draft(), "");
        assert_eq!(kernel.history(), ["what is silk?"]);
    }

    #[test]
    fn a_steer_and_an_interrupt_carry_their_mode() {
        let mut kernel = PromptKernel::new();
        let fired = pulses(&mut kernel, |kernel, cx| {
            kernel.send("go on", MODE_STEER, cx);
        });
        assert_eq!(fired, [json!({"text": "go on", "mode": MODE_STEER})]);
        let fired = pulses(&mut kernel, |kernel, cx| {
            kernel.send("stop that", MODE_INTERRUPT, cx);
        });
        assert_eq!(fired, [json!({"text": "stop that", "mode": MODE_INTERRUPT})]);
        // An empty box sends nothing at all.
        let fired = pulses(&mut kernel, |kernel, cx| {
            assert_eq!(kernel.send("   ", MODE_QUEUE, cx), ActionOutcome::Continue);
        });
        assert!(fired.is_empty());
        assert_eq!(kernel.sent(), "stop that", "an empty send does not overwrite what was sent");
    }

    #[test]
    fn the_history_dedupes_a_resend_and_caps_at_fifty() {
        let mut kernel = PromptKernel::new();
        for text in ["a", "a", "b"] {
            let _ = pulses(&mut kernel, |kernel, cx| {
                kernel.send(text, MODE_QUEUE, cx);
            });
        }
        assert_eq!(kernel.history(), ["a", "b"]);
        for n in 0..60 {
            let _ = pulses(&mut kernel, |kernel, cx| {
                kernel.send(&format!("m{n}"), MODE_QUEUE, cx);
            });
        }
        assert_eq!(kernel.history().len(), HISTORY_MAX);
        assert_eq!(kernel.history()[HISTORY_MAX - 1], "m59");
    }

    #[test]
    fn stop_is_press_twice_inside_the_window() {
        let mut kernel = PromptKernel::new();
        let first = pulses(&mut kernel, |kernel, cx| kernel.stop(false, cx));
        assert_eq!(first, [json!({"action": "stop", "force": false})]);
        assert!(kernel.force_offered());
        let second = pulses(&mut kernel, |kernel, cx| kernel.stop(false, cx));
        assert_eq!(second, [json!({"action": "stop", "force": true})]);
        assert!(!kernel.force_offered(), "a force stop ends the escalation");
        // A third press starts over rather than staying at force.
        let third = pulses(&mut kernel, |kernel, cx| kernel.stop(false, cx));
        assert_eq!(third, [json!({"action": "stop", "force": false})]);
    }

    #[test]
    fn an_explicit_force_stop_does_not_need_a_first_press() {
        let mut kernel = PromptKernel::new();
        let fired = pulses(&mut kernel, |kernel, cx| kernel.force_stop(cx));
        assert_eq!(fired, [json!({"action": "stop", "force": true})]);
        assert!(!kernel.force_offered());
    }

    #[test]
    fn a_window_that_has_passed_offers_no_force_again() {
        let mut kernel = PromptKernel::new();
        // The window is eight seconds; a press "nine seconds ago" is what a
        // stale control looks like, and the escalation is gone by then.
        kernel.soft_stop_at = Instant::now().checked_sub(FORCE_WINDOW + Duration::from_secs(1));
        assert!(!kernel.force_offered());
        let fired = pulses(&mut kernel, |kernel, cx| kernel.stop(false, cx));
        assert_eq!(fired, [json!({"action": "stop", "force": false})]);
    }

    #[test]
    fn new_chat_clears_and_resets_the_escalation() {
        let mut kernel = PromptKernel::new();
        let mut sink = RecordingSink::new();
        {
            let mut cx = SilkCx::detached("uid-prompt", &mut sink);
            kernel.stop(false, &mut cx);
            kernel.new_chat(&mut cx);
        }
        assert!(!kernel.force_offered());
        let fired: Vec<Value> = sink
            .frames()
            .iter()
            .filter_map(|frame| match frame {
                crate::sinks::Frame::Pulse { value, .. } => Some(value.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(fired, [json!({"action": "stop", "force": false}), json!({"action": "clear"})]);
    }

    #[test]
    fn the_three_buttons_read_the_box_and_act() {
        let mut kernel = PromptKernel::new();
        kernel.set_draft("  hello  ");
        let fired = pulses(&mut kernel, |kernel, cx| {
            assert_eq!(kernel.on_action("btn_send", cx).unwrap(), ActionOutcome::Reevaluate);
        });
        assert_eq!(fired, [json!("hello")]);
        let fired = pulses(&mut kernel, |kernel, cx| {
            assert_eq!(kernel.on_action("btn_stop", cx).unwrap(), ActionOutcome::Continue);
        });
        assert_eq!(fired, [json!({"action": "stop", "force": false})]);
        let fired = pulses(&mut kernel, |kernel, cx| {
            assert_eq!(kernel.on_action("btn_new", cx).unwrap(), ActionOutcome::Continue);
        });
        assert_eq!(fired, [json!({"action": "clear"})]);
        // A button this kind does not draw is a no-op, not a failure.
        let fired = pulses(&mut kernel, |kernel, cx| {
            assert_eq!(kernel.on_action("btn_nonsense", cx).unwrap(), ActionOutcome::Continue);
        });
        assert!(fired.is_empty());
    }

    #[test]
    fn compute_answers_the_prompt_output() {
        let mut kernel = PromptKernel::new();
        let mut sink = RecordingSink::new();
        {
            let mut cx = SilkCx::detached("uid-prompt", &mut sink);
            kernel.send("first", MODE_QUEUE, &mut cx);
        }
        let mut cx = SilkCx::detached("uid-prompt", &mut sink);
        let outputs = kernel.compute(&PortValues::new(), &mut cx).unwrap();
        assert_eq!(outputs.get(PROMPT_PORT), Some(&json!("first")));
        assert_eq!(outputs.len(), 1, "a prompt node has one text output");
    }

    #[test]
    fn the_state_round_trips_and_caps_its_history() {
        let mut kernel = PromptKernel::new();
        for n in 0..60 {
            let _ = pulses(&mut kernel, |kernel, cx| {
                kernel.send(&format!("m{n}"), MODE_QUEUE, cx);
            });
        }
        kernel.set_draft("half");
        let state = kernel.get_state();
        assert_eq!(state["sent"], "m59");
        assert_eq!(state["draft"], "half");
        assert_eq!(state["history"].as_array().expect("a list").len(), HISTORY_MAX);

        let mut restored = PromptKernel::new();
        restored.set_state(&state);
        assert_eq!(restored.sent(), "m59");
        assert_eq!(restored.draft(), "half");
        assert_eq!(restored.history().len(), HISTORY_MAX);
    }

    #[test]
    fn a_v6_state_restores_its_conversation() {
        let mut kernel = PromptKernel::new();
        kernel.set_state(&json!({
            "widget_data": {"btn_send": "Send", "btn_stop": "Stop", "btn_new": "New"},
            "silk_prompt": {"sent": "hi", "history": ["hey", ""], "draft": "typing"},
        }));
        assert_eq!(kernel.sent(), "hi");
        assert_eq!(kernel.history(), ["hey"]);
        assert_eq!(kernel.draft(), "typing");
        // Nothing at all is an empty prompt, not a failed restore.
        kernel.set_state(&Value::Null);
        assert_eq!(kernel.get_state(), json!({"sent": "", "history": [], "draft": ""}));
    }

    #[test]
    fn a_payloads_text_and_mode_are_read_the_way_the_agent_reads_them() {
        assert_eq!(text_of(&json!("hi")).unwrap().as_deref(), Some("hi"));
        assert_eq!(text_of(&json!({"text": " hi ", "mode": "steer"})).unwrap().as_deref(), Some("hi"));
        assert_eq!(mode_of(&json!({"text": "hi", "mode": "steer"})), MODE_STEER);
        assert_eq!(mode_of(&json!("hi")), MODE_QUEUE);
        // An action is not a message; a blank one is not either.
        assert_eq!(text_of(&json!({"action": "clear"})).unwrap(), None);
        assert_eq!(text_of(&json!("   ")).unwrap(), None);
        assert_eq!(text_of(&Value::Null).unwrap(), None);
        assert_eq!(text_of(&json!(true)).unwrap(), None);
        let error = text_of(&json!({"text": 7})).unwrap_err();
        assert_eq!(error.message, "a message's 'text' must be text, got an integer");
        let error = text_of(&json!([1])).unwrap_err();
        assert_eq!(error.message, "a message must be text, got a list");
    }

    #[test]
    fn the_declaration_is_the_one_the_registry_publishes() {
        let declaration = PromptKernel::declaration();
        assert_eq!(declaration["kind"], "silk.prompt");
        assert_eq!(declaration["execution"], "active");
        assert!(
            declaration["meta"].get("supersedes").is_none(),
            "SilkPromptNode: a v7 declaration aliases no V6 class"
        );
        assert_eq!(declaration["state"]["api"], 3, "V6's node_state_api");
        assert_eq!(declaration["ports"]["outputs"].as_array().expect("ports").len(), 2);
        assert!(declaration["ports"]["inputs"].as_array().expect("ports").is_empty());
        for control in declaration["controls"].as_array().expect("controls") {
            assert_eq!(control["kind"], "action");
            assert_eq!(control["role"], "ACTION");
            assert_eq!(control["persisted"], false);
            assert!(control.get("widget_class").is_none(), "{control}");
        }
    }
}
