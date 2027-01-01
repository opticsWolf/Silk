// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! One run of an external ACP agent: what `silk.acp_agent` starts.
//!
//! ```text
//! AcpJob::run ─► connect (or keep the connection) ─► set the mode ─► prompt ─┐
//!                                                        ▲                  │
//!                                                        └── a message waits ┘
//! ```
//!
//! A run is registered in `runtime.runs` like one of Silk's own, so Stop, the
//! Run Queue and messages sent while it works all reach it through its
//! [`RunControl`]. ACP has no way to put a message into a running turn: a queued
//! or a steering message is the next turn, and an interrupting one ends the
//! current turn first.
//!
//! ## What outlives a run
//!
//! [`Memory`] is the node's and the run's together: the connection (a child
//! process with its session), the conversation, and the session's name. A run
//! that was replaced by a newer one may still be ending; it finds another run's
//! id there and leaves everything as it is.
//!
//! ## The time limit counts work
//!
//! The clock stands still while a question waits for the person. Ten minutes
//! away from the desk are not ten minutes of work.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use serde_json::{json, Value};
use silk_acp::client::{AcpClient, AgentSpec, Picture, Prompt, SessionUpdate, Turn, UpdateSink};
use silk_core::control::merge_texts;
use silk_core::{pictures, Answerer, Decision, DecisionRequest, RunControl, StopLevel};
use silk_runtime::{DecisionRegistry, RunRegistration, SilkRuntime};
use silk_wire::RunId;
use tokio::sync::watch;

use crate::kernel::{DetachedLive, DetachedOutcome, NodeError, Outputs};

use super::acp_agent::{DONE_PORT, EVENTS_PORT, RESPONSE_PORT, SESSION_PORT, STATUS_CONTROL};
use super::acp_presets::{mode_of, Approval, Preset};
use super::acp_told::{Heard, Told};
use super::agent::{CHAT_CONTROL, DECISION_CONTROL};

/// How long starting the program and opening a session may take. The first start
/// of Claude Code's adapter downloads it.
pub const LAUNCH_WAIT: Duration = Duration::from_secs(180);

/// How long an agent that was asked to stop may take. After that its process is
/// closed.
pub const STOP_WAIT: Duration = Duration::from_secs(10);

/// How often a running turn looks for a stop, an interrupt and the time limit.
const LOOK: Duration = Duration::from_millis(100);

/// How long a tool call's arguments must be quiet to be shown.
const SETTLED: Duration = Duration::from_millis(300);

/// What a question is answered with when its turn is over before the person was.
const WITHDRAWN: &str = "the turn ended before this was answered";

/// A session an agent can be asked to open again.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Resume {
    pub session: String,
    /// Which agent has it, and for which folder.
    pub agent: String,
    pub cwd: String,
}

impl Resume {
    pub fn to_value(&self) -> Value {
        json!({"session": self.session, "agent": self.agent, "cwd": self.cwd})
    }

    pub fn from_value(value: &Value) -> Option<Self> {
        let text = |name: &str| value[name].as_str().filter(|text| !text.is_empty()).map(str::to_string);
        Some(Resume { session: text("session")?, agent: text("agent")?, cwd: text("cwd")? })
    }
}

/// One child process, and the session it holds for this node.
pub struct Connection {
    client: AcpClient,
    spec: AgentSpec,
    cwd: PathBuf,
    session: String,
    /// The mode the session started in, to return to.
    first_mode: Option<String>,
    /// This node set another one.
    moved: bool,
}

/// What a node keeps between its runs.
#[derive(Default)]
pub struct Memory {
    /// The run this belongs to now.
    pub run: Option<RunId>,
    pub connection: Option<Connection>,
    pub conv: String,
    /// The conversation as `silk_core::Message`s, for the Transcript panel.
    pub history: Vec<Value>,
    pub resume: Option<Resume>,
    /// Messages nobody answered yet: the next run's prompt.
    pub pending: Option<String>,
    /// Clear was pressed during the run.
    pub clear: bool,
}

impl Memory {
    /// Forget the conversation. The next run opens a new session.
    pub fn forget(&mut self, conv: String) {
        self.connection = None;
        self.history.clear();
        self.resume = None;
        self.pending = None;
        self.clear = false;
        self.conv = conv;
    }

    /// Keep *text* for the next run, after what already waits for it.
    pub fn wait_for_next(&mut self, text: &str) {
        self.pending = Some(match self.pending.take() {
            Some(before) => format!("{before}\n\n{text}"),
            None => text.to_string(),
        });
    }

    /// The node's saved state.
    pub fn to_state(&self) -> Value {
        json!({
            "conv_id": self.conv,
            "history": self.history,
            "acp": self.resume.as_ref().map(Resume::to_value),
            "pending_prompt": self.pending,
        })
    }
}

/// [`Memory`], shared by the node and its run.
pub type SharedMemory = Arc<Mutex<Memory>>;

/// A lock that a panic elsewhere does not close for good.
pub fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|error| error.into_inner())
}

/// What the ports ask for.
#[derive(Clone, Debug)]
pub struct Order {
    pub prompt: String,
    pub preset: Preset,
    pub approval: Approval,
    pub spec: AgentSpec,
    pub cwd: PathBuf,
    /// How long one turn may work.
    pub limit: Duration,
}

impl Order {
    /// Which agent this is, as [`Resume`] names it. What a permission setting
    /// adds to the launch does not make it another one.
    pub fn agent(&self) -> String {
        format!("{} {}", self.preset.id(), self.spec.command_line())
    }

    fn cwd_text(&self) -> String {
        self.cwd.to_string_lossy().into_owned()
    }
}

/// How the last turn ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cut {
    /// The person stopped the run.
    Stopped,
    /// A message interrupted the turn.
    Interrupted,
    /// It worked longer than it may.
    TimedOut,
    /// The agent ended it because the person said no to a question.
    Refused,
}

/// The agent's questions, asked in Silk's own inbox.
///
/// The panel is told when a question opens and when it is gone, and how many are
/// open decides whether the time limit counts.
struct Questions {
    inbox: DecisionRegistry,
    ears: Arc<Ears>,
    open: AtomicUsize,
    /// Set when the turn is being cut: nobody waits for an answer any more.
    cut: watch::Sender<bool>,
    /// The last answer was the person's no.
    refused: AtomicBool,
    /// Who asks.
    name: &'static str,
}

/// One open question; dropping it is the end of it, answered or not.
struct Open<'a>(&'a Questions);

impl Drop for Open<'_> {
    fn drop(&mut self) {
        self.0.open.fetch_sub(1, Ordering::AcqRel);
        self.0.ears.live.display(DECISION_CONTROL, Value::Null);
        self.0.ears.doing("working");
    }
}

#[async_trait]
impl Answerer for Questions {
    async fn answer(&self, request: &DecisionRequest) -> Decision {
        let mut cut = self.cut.subscribe();
        self.ears.before_question();
        self.open.fetch_add(1, Ordering::AcqRel);
        // Declared before the ticket, so the ticket goes first: when the panel
        // is told that the question is gone, it is.
        let _open = Open(self);
        // A person reads who asks, not how the two programs are connected.
        let mut request = request.clone();
        if let Some(asked) = request.reason.strip_prefix(silk_acp::client::ASKS) {
            request.reason = format!("{} asks{asked}", self.name);
        }
        let ticket = self.inbox.open(request.clone());
        self.ears.doing("waiting for an answer");
        self.ears.live.display(
            DECISION_CONTROL,
            json!({
                "id": request.id,
                "kind": "tool",
                "prompt": request.reason,
                "tool": request.tool,
                "args": request.args_preview,
            }),
        );
        tokio::select! {
            decision = ticket.wait() => {
                self.refused.store(matches!(decision, Decision::Deny { .. }), Ordering::Release);
                decision
            }
            _ = cut.wait_for(|cut| *cut) => Decision::deny(WITHDRAWN),
        }
    }
}

/// Hears the agent's updates and tells the host.
struct Ears {
    live: Arc<dyn DetachedLive>,
    told: Mutex<Told>,
    doing: Mutex<&'static str>,
}

impl Ears {
    /// What the agent is doing now, said once per change.
    fn doing(&self, what: &'static str) {
        let mut doing = lock(&self.doing);
        if *doing != what {
            *doing = what;
            self.live.progress(0.0, Some(what));
        }
    }

    fn tell(&self, heard: Vec<Heard>) {
        for one in heard {
            match one {
                Heard::Text(text) => {
                    self.doing("writing");
                    self.live.stream(RESPONSE_PORT, json!(text));
                    self.live.display(CHAT_CONTROL, json!(text));
                }
                Heard::Thinking => self.doing("thinking"),
                Heard::Event(event) => {
                    if event["type"] == "tool.call" {
                        self.doing("using a tool");
                    }
                    self.live.stream(EVENTS_PORT, event);
                }
            }
        }
    }

    fn asked(&self, text: &str, first: bool) {
        let event = lock(&self.told).asked(text, first);
        self.live.stream(EVENTS_PORT, event);
    }

    fn settled(&self) {
        let heard = lock(&self.told).settled(SETTLED);
        self.tell(heard);
    }

    fn before_question(&self) {
        let heard = lock(&self.told).questioned();
        self.tell(heard);
    }

    fn ended(&self, cut: bool) {
        let heard = lock(&self.told).ended(cut);
        self.tell(heard);
    }

    fn status(&self, text: impl Into<String>) {
        self.live.display(STATUS_CONTROL, json!(text.into()));
    }
}

impl UpdateSink for Ears {
    fn update(&self, _session: &str, update: &SessionUpdate) {
        let heard = lock(&self.told).heard(update);
        self.tell(heard);
    }
}

/// One run, with everything it needs: it borrows nothing from the node.
pub struct AcpJob {
    pub runtime: Arc<SilkRuntime>,
    pub order: Order,
    pub memory: SharedMemory,
    pub run_id: RunId,
}

/// What a run has to show when it ends.
struct Ending {
    turn: Turn,
    cut: Option<Cut>,
    session: String,
    note: Option<String>,
}

impl AcpJob {
    /// Run to the end, and finish *live* exactly once on every way out.
    pub async fn run(self, registration: RunRegistration, live: Arc<dyn DetachedLive>) {
        let history = lock(&self.memory).history.clone();
        let ears = Arc::new(Ears {
            live: live.clone(),
            told: Mutex::new(Told::with_history(&history)),
            doing: Mutex::new(""),
        });
        let control = registration.control().clone();
        ears.asked(&self.order.prompt, true);
        let ended = self.converse(&ears, &control).await;
        let waiting = merge_texts(&control.end());
        let (turns, tools, steps) = {
            let told = lock(&ears.told);
            (told.turns(), told.tools(), told.turn().clone())
        };
        let (state, cleared) = self.keep(turns, &waiting);
        if cleared {
            live.stream(EVENTS_PORT, json!({"type": "context_cleared"}));
        }
        // The run is over for everyone who looks before the host hears of it.
        drop(registration);
        let name = self.order.preset.label();
        match ended {
            Err(message) => {
                let message = explained(self.order.preset, &message);
                ears.status(format!("{name}: {message}"));
                live.finish(DetachedOutcome::failed(&NodeError::new(message)));
            }
            Ok(ending) => {
                let mut line = ending_line(name, &ending.turn, ending.cut, tools);
                if let Some(note) = ending.note {
                    line = format!("{line} {note}");
                }
                if !waiting.is_empty() && !cleared {
                    line.push_str(" Your waiting message goes out with the next run.");
                }
                let stop =
                    if ending.cut == Some(Cut::TimedOut) { "timeout" } else { ending.turn.stop_name() };
                let more = json!({
                    "updates": ending.turn.updates,
                    "tool_calls": tools,
                    "stop_reason": stop,
                    "cancelled": ending.turn.cancelled(),
                });
                let run = self.run_id.to_string();
                let said = if cleared {
                    json!({"type": "context_cleared"})
                } else {
                    steps.finish(&run, &self.order.prompt, &ending.turn.text, more)
                };
                let outputs = Outputs::new()
                    .with(RESPONSE_PORT, json!(ending.turn.text))
                    .with(SESSION_PORT, json!(ending.session))
                    .with(EVENTS_PORT, said);
                live.finish(DetachedOutcome::Complete {
                    outputs,
                    pulses: vec![(DONE_PORT.to_string(), json!(true))],
                    displays: vec![(STATUS_CONTROL.to_string(), json!(line))],
                    state: Some(state),
                });
            }
        }
    }

    /// Whether the node still looks at this run.
    fn is_current(&self, memory: &Memory) -> bool {
        memory.run.as_ref() == Some(&self.run_id)
    }

    /// Write the conversation back; the node's state, and whether Clear was
    /// pressed while the run worked.
    fn keep(&self, turns: Vec<Value>, waiting: &str) -> (Value, bool) {
        let mut memory = lock(&self.memory);
        if !self.is_current(&memory) {
            return (memory.to_state(), false);
        }
        memory.run = None;
        let cleared = memory.clear;
        if cleared {
            memory.forget(super::acp_agent::new_conversation());
        } else {
            memory.history = turns;
            if !waiting.is_empty() {
                memory.wait_for_next(waiting);
            }
        }
        (memory.to_state(), cleared)
    }

    /// The turns of this run: the prompt's, and one for what was written while
    /// the one before it worked.
    async fn converse(&self, ears: &Arc<Ears>, control: &RunControl) -> Result<Ending, String> {
        let opened = tokio::select! {
            opened = tokio::time::timeout(LAUNCH_WAIT, self.connection(ears)) => match opened {
                Ok(opened) => opened?,
                Err(_) => return Err(format!("it did not start within {} s", LAUNCH_WAIT.as_secs())),
            },
            () = control.stopped() => return Ok(Ending::before_it_began()),
        };
        let (mut connection, forgot) = opened;
        let mut text = self.order.prompt.clone();
        loop {
            let unset = self.aim(&mut connection).await?;
            ears.status(format!("{} is working…", self.order.preset.label()));
            ears.doing("working");
            // A turn that fails takes its connection with it: the next run
            // starts a new process and opens the session again.
            let (turn, cut) = self.turn(&connection, &text, ears, control).await?;
            ears.ended(turn.cancelled());
            let next = match cut {
                Some(Cut::Stopped | Cut::TimedOut) => Vec::new(),
                _ => control.next_or_end(),
            };
            if next.is_empty() {
                let session = connection.session.clone();
                let mut memory = lock(&self.memory);
                if self.is_current(&memory) {
                    memory.connection = Some(connection);
                }
                let note = [unset, forgot].into_iter().flatten().reduce(|one, two| format!("{one} {two}"));
                return Ok(Ending { turn, cut, session, note });
            }
            text = merge_texts(&next);
            lock(&ears.told).answered(&turn.text);
            ears.asked(&text, false);
        }
    }

    /// The connection the node has, when it still fits, or a new one; and a note
    /// when the agent does not know the conversation so far.
    async fn connection(&self, ears: &Ears) -> Result<(Connection, Option<String>), String> {
        let order = &self.order;
        let (kept, resume, talked) = {
            let mut memory = lock(&self.memory);
            (memory.connection.take(), memory.resume.clone(), !memory.history.is_empty())
        };
        if let Some(kept) = kept {
            if kept.spec == order.spec && kept.cwd == order.cwd && kept.client.is_connected() {
                return Ok((kept, None));
            }
        }
        ears.status(format!("Starting {}…", order.preset.label()));
        ears.doing("starting");
        let client = AcpClient::connect(order.spec.clone()).await.map_err(|error| error.message)?;
        let known = resume.filter(|known| known.agent == order.agent() && known.cwd == order.cwd_text());
        let again = match known {
            Some(known) => client.resume_session(&known.session, &order.cwd).await.ok(),
            None => None,
        };
        let forgot = talked && again.is_none();
        let opened = match again {
            Some(opened) => opened,
            None => client.open_session(&order.cwd).await.map_err(|error| error.message)?,
        };
        {
            let mut memory = lock(&self.memory);
            if self.is_current(&memory) {
                memory.resume =
                    Some(Resume { session: opened.id.clone(), agent: order.agent(), cwd: order.cwd_text() });
            }
        }
        let connection = Connection {
            client,
            spec: order.spec.clone(),
            cwd: order.cwd.clone(),
            session: opened.id,
            first_mode: opened.mode,
            moved: false,
        };
        let note =
            forgot.then(|| "It started a new session and does not know the messages before.".to_string());
        Ok((connection, note))
    }

    /// Put the session into the mode that means the person's choice. Before
    /// every turn, because an agent may change its mode by itself.
    ///
    /// A mode that cannot be set is an error wherever the agent would then do
    /// more than the person allowed. Only a custom program may go on without
    /// one, with a note: nobody knows its modes.
    async fn aim(&self, connection: &mut Connection) -> Result<Option<String>, String> {
        let (preset, approval) = (self.order.preset, self.order.approval);
        let Some(mode) = mode_of(preset, approval) else {
            if approval == Approval::Plan {
                return Err("it has no mode that only plans; choose another permission".to_string());
            }
            if let (true, Some(first)) = (connection.moved, connection.first_mode.clone()) {
                let set = connection.client.set_mode(&connection.session, &first).await;
                set.map_err(|error| error.message)?;
                connection.moved = false;
            }
            return Ok(None);
        };
        match connection.client.set_mode(&connection.session, mode).await {
            Ok(()) => {
                connection.moved = true;
                Ok(None)
            }
            Err(_) if preset == Preset::Custom && approval != Approval::Plan => {
                Ok(Some("It has no such permission setting and follows its own rules.".to_string()))
            }
            Err(error) => Err(format!("the permission setting could not be applied: {}", error.message)),
        }
    }

    /// One prompt, until the agent ends it or it is cut.
    async fn turn(
        &self,
        connection: &Connection,
        text: &str,
        ears: &Arc<Ears>,
        control: &RunControl,
    ) -> Result<(Turn, Option<Cut>), String> {
        let questions = Arc::new(Questions {
            inbox: self.runtime.decisions.clone(),
            ears: ears.clone(),
            open: AtomicUsize::new(0),
            cut: watch::Sender::new(false),
            refused: AtomicBool::new(false),
            name: self.order.preset.label(),
        });
        let (words, shown) = pictures::named(text);
        let pictures = shown.iter().filter(|one| one.is_raster()).filter_map(|one| {
            let bytes = pictures::bytes(&one.blob)?;
            Some(Picture { mime: one.mime.clone(), bytes: bytes.to_vec() })
        });
        let prompt = Prompt::new(&connection.session, &words, questions.clone())
            .sink(ears.clone())
            .pictures(pictures.collect())
            .run_id(self.run_id.to_string());
        let mut asking = std::pin::pin!(connection.client.prompt(prompt));
        let mut look = tokio::time::interval(LOOK);
        look.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        let (mut worked, mut before) = (Duration::ZERO, Instant::now());
        let mut cut: Option<(Cut, Instant)> = None;
        loop {
            tokio::select! {
                answer = asking.as_mut() => {
                    let turn = answer.map_err(|error| error.message)?;
                    let cut = cut.map(|(cut, _)| cut);
                    // Some agents end the turn on a no.
                    let refused = turn.cancelled() && questions.refused.load(Ordering::Acquire);
                    return Ok((turn, cut.or(refused.then_some(Cut::Refused))));
                }
                _ = look.tick() => {}
            }
            ears.settled();
            let now = Instant::now();
            if questions.open.load(Ordering::Acquire) == 0 {
                worked += now - before;
            }
            before = now;
            if let Some((_, since)) = cut {
                if now - since > STOP_WAIT {
                    return Err("it did not stop when asked, so it was closed".to_string());
                }
                continue;
            }
            let wanted = if control.stop_level() > StopLevel::None {
                Cut::Stopped
            } else if control.interrupt_pending() {
                Cut::Interrupted
            } else if worked > self.order.limit {
                Cut::TimedOut
            } else {
                continue;
            };
            // Refused only while the prompt is not on its way yet; then the
            // next look asks again.
            if connection.client.cancel(&connection.session).is_ok() {
                questions.cut.send_replace(true);
                cut = Some((wanted, now));
            }
        }
    }
}

impl Ending {
    /// Stopped while the program was still starting.
    fn before_it_began() -> Self {
        Ending {
            turn: Turn {
                session_id: String::new(),
                stop_reason: silk_acp::client::StopReason::Cancelled,
                text: String::new(),
                updates: 0,
            },
            cut: Some(Cut::Stopped),
            session: String::new(),
            note: None,
        }
    }
}

/// How a run ended, in one line under the node.
fn ending_line(name: &str, turn: &Turn, cut: Option<Cut>, tools: usize) -> String {
    let ending = match (cut, turn.stop_name()) {
        (Some(Cut::TimedOut), _) => "was stopped at the time limit",
        (Some(Cut::Refused), _) => "stopped after your no",
        (Some(Cut::Stopped), _) | (_, "cancelled") => "was stopped",
        (_, "max_tokens") => "reached its token limit",
        (_, "max_turn_requests") => "reached its limit of steps",
        (_, "refusal") => "refused to answer",
        _ => "finished",
    };
    let words = match turn.text.split_whitespace().count() {
        1 => "1 word".to_string(),
        words => format!("{words} words"),
    };
    let tools = match tools {
        0 => String::new(),
        1 => ", 1 tool call".to_string(),
        tools => format!(", {tools} tool calls"),
    };
    format!("{name} {ending}: {words}{tools}.")
}

/// *message*, with what to do about it where that is known.
fn explained(preset: Preset, message: &str) -> String {
    let low = message.to_ascii_lowercase();
    let login = ["authenticat", "unauthorized", "log in", "login"].iter().any(|word| low.contains(word));
    let missing = ["program not found", "no such file", "cannot find", "not recognized"]
        .iter()
        .any(|word| low.contains(word));
    let advice = match preset {
        Preset::ClaudeCode if login => "Sign in first: run `claude` once in a terminal.",
        Preset::OpenCode if login => "Sign in first: run `opencode auth login` in a terminal.",
        Preset::ClaudeCode if missing => "Claude Code is started with `npx`, which comes with Node.js.",
        Preset::OpenCode if missing => "Install OpenCode first.",
        Preset::Silk if missing => "`silk-cli` must be in a folder of PATH.",
        Preset::Custom if missing => "Check the program in Command.",
        _ => return message.to_string(),
    };
    format!("{} {advice}", with_stop(message))
}

fn with_stop(message: &str) -> String {
    let message = message.trim_end();
    if message.ends_with(['.', '!', '?']) {
        message.to_string()
    } else {
        format!("{message}.")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use silk_acp::client::StopReason;

    fn turn(stop_reason: StopReason, text: &str) -> Turn {
        Turn { session_id: "s1".into(), stop_reason, text: text.into(), updates: 1 }
    }

    #[test]
    fn the_ending_is_one_sentence() {
        let done = turn(StopReason::EndTurn, "All done");
        assert_eq!(ending_line("OpenCode", &done, None, 0), "OpenCode finished: 2 words.");
        assert_eq!(ending_line("OpenCode", &done, None, 1), "OpenCode finished: 2 words, 1 tool call.");
        let cut = turn(StopReason::Cancelled, "Half");
        assert_eq!(
            ending_line("Silk", &cut, Some(Cut::Stopped), 3),
            "Silk was stopped: 1 word, 3 tool calls."
        );
        assert!(ending_line("Silk", &cut, Some(Cut::TimedOut), 0).contains("time limit"));
        assert!(ending_line("Silk", &cut, Some(Cut::Refused), 0).contains("after your no"));
    }

    #[test]
    fn a_failure_says_what_to_do() {
        let said = explained(Preset::ClaudeCode, "the agent refused 'session/new': Authentication required");
        assert!(said.ends_with("Sign in first: run `claude` once in a terminal."), "{said}");
        assert!(explained(Preset::ClaudeCode, "program not found").contains("Node.js"));
        assert_eq!(explained(Preset::OpenCode, "it broke"), "it broke");
    }

    #[test]
    fn the_state_brings_the_session_back() {
        let resume = Resume { session: "s1".into(), agent: "opencode x".into(), cwd: "/w".into() };
        assert_eq!(Resume::from_value(&resume.to_value()), Some(resume));
        assert_eq!(Resume::from_value(&Value::Null), None);
    }

    #[test]
    fn waiting_messages_are_kept_in_order_and_clear_forgets_them() {
        let mut memory = Memory { conv: "c1".into(), ..Memory::default() };
        memory.wait_for_next("one");
        memory.wait_for_next("two");
        assert_eq!(memory.to_state()["pending_prompt"], "one\n\ntwo");
        memory.forget("c2".into());
        assert_eq!(
            memory.to_state(),
            json!({"conv_id": "c2", "history": [], "acp": null, "pending_prompt": null})
        );
    }
}
