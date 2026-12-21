// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.acp_agent` (§14, §20 M-S10): form **D** — a declaration and a kernel.
//!
//! One node for one **external** agent. Where `silk.agent` runs Silk's own
//! `AgentLoop` over a model, this runs one turn on another ACP agent —
//! `silk-cli acp`, Claude Code, Codex, a Zed external agent — through
//! [`silk_acp::client::AcpClient`], which owns the child process, the
//! handshake and the notifications. Everything the protocol adds is a port:
//!
//! | port | what it carries |
//! |---|---|
//! | `prompt` | the turn's text |
//! | `cwd` | the session's directory, and the root the agent's file tools get |
//! | `command`, `args` | what to launch |
//! | `env_passthrough` | the variable *names* the child inherits from here |
//! | `timeout_s` | the ceiling on one turn |
//! | `response`, `session_id` | what the agent said, and the session it said it in |
//! | `events` | every `session/update` the turn sent, in order, then a summary |
//!
//! ## The permissions are Silk's, not the external agent's
//!
//! The agent's `session/request_permission` reaches this node as a
//! [`DecisionRequest`](silk_core::DecisionRequest) and goes to
//! `runtime.decisions` — the same inbox D59 gives every other run. So a
//! person sees one list of questions whatever the agent, a `Deny` there is a
//! refusal in the external agent too (the `reject` option goes back), and a
//! node computed without a runtime says so rather than silently refusing every
//! call the agent makes.
//!
//! ## One connection, one session, one turn per prompt
//!
//! A turn takes minutes, and a graph re-evaluates for reasons a prompt has
//! nothing to do with (`silk.agent` has the same problem and answers it with a
//! pulse). The rule here is the prompt itself: **the same prompt, agent and
//! directory answer with the turn they already ran** — no second child, no
//! second turn, and no duplicate work in the external agent. A changed prompt
//! runs; a changed `command` or `cwd` closes that connection and opens another. The
//! connection is kept (not rebuilt per evaluation) because the agent's own
//! session — its history, its files, its context — is what makes a second
//! prompt cheap.
//!
//! The connection and its session are **not** saved with the node's state:
//! `logic_state` outlives the child, and a saved handle to a process that has
//! exited would be a session id nobody answers.
//!
//! ## Why the events are replayed rather than streamed into the node
//!
//! `compute` is synchronous and hands the host a borrowed sink, while the
//! agent's updates arrive on the runtime's tasks. §15.2's one sync->async
//! bridge is [`SilkCx::wait`], and M-S9a's lesson is that a kind which opens a
//! second channel to stream *during* a blocking `compute` has built a second
//! timeout policy. So the turn runs inside one `wait`, the collector keeps
//! every update **as it arrives** (that is the live streaming, and the client
//! streams it), and the frames are replayed onto `events` in order when the
//! turn ends — the same shape `silk.agent`'s synchronous path uses.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use serde_json::{json, Value};
use silk_acp::client::{AcpClient, AgentSpec, Collector, Prompt, Turn, UpdateSink};
use silk_core::Answerer;

use crate::kernel::{NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::registry::KindEntry;

use super::controls;
use super::parse_declaration;

/// The kind's declaration (`declarations/silk.acp_agent.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.acp_agent.json");

/// The turn's text.
pub const PROMPT_PORT: &str = "prompt";
/// The session's directory, and the root the agent's file tools are granted.
pub const CWD_PORT: &str = "cwd";
/// The program to launch.
pub const COMMAND_CONTROL: &str = "command";
/// Its arguments, whitespace separated.
pub const ARGS_CONTROL: &str = "args";
/// The environment variable names the child inherits.
pub const ENV_CONTROL: &str = "env_passthrough";
/// The ceiling on one turn, in seconds.
pub const TIMEOUT_CONTROL: &str = "timeout_s";
/// What the agent said.
pub const RESPONSE_PORT: &str = "response";
/// The ACP session this node keeps with that agent.
pub const SESSION_PORT: &str = "session_id";
/// Every `session/update` the turn sent, then its summary.
pub const EVENTS_PORT: &str = "events";
/// The status line.
pub const STATUS_CONTROL: &str = "status";

/// The command a blank `command` launches: Silk's own ACP server, which is what
/// makes a second Silk a worker of the first.
pub const DEFAULT_COMMAND: &str = silk_acp::client::DEFAULT_COMMAND;

/// One turn's default ceiling: a long reflexion is minutes, and a wedged agent
/// still has to end.
pub const DEFAULT_TIMEOUT_S: i64 = 600;

/// How long launching the child and opening a session may take. The handshake
/// is two round trips on a pipe; a minute is a wedged process, not a slow one.
pub const LAUNCH_WAIT: Duration = Duration::from_secs(60);

/// How much longer the evaluation waits than the turn's own ceiling, so the
/// client's timeout (which cancels the turn and says so) is the one that fires.
pub const SLACK: Duration = Duration::from_secs(30);

/// What [`SilkCx::wait`] names, in both of its errors.
pub const CONNECTING: &str = "launching the external ACP agent";
pub const OPENING: &str = "opening an ACP session";
pub const ASKING: &str = "waiting for the external agent's turn";

/// What the status line says before anything ran.
pub const IDLE_STATUS: &str = "Not connected.";

/// `silk.acp_agent`'s registry entry.
pub const ENTRY: KindEntry = KindEntry { id: "silk.acp_agent", declaration: DECLARATION, make: new_kernel };

/// A new `silk.acp_agent` kernel: what [`KindEntry::make`] hands a node.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(AcpAgentKernel::default())
}

/// One live connection, with the session it holds and what it was launched for.
struct Live {
    client: Arc<AcpClient>,
    session: String,
    cwd: String,
    command: String,
}

/// The turn a prompt already ran: what a re-evaluation with the same prompt,
/// the same agent and the same directory answers instead of asking twice.
struct Answered {
    prompt: String,
    cwd: String,
    command: String,
    response: String,
    session: String,
}

/// The `silk.acp_agent` kernel.
#[derive(Default)]
pub struct AcpAgentKernel {
    /// The connection kept between evaluations (§5's rule that a kind names a
    /// resource rather than rebuilding one).
    live: Option<Live>,
    /// The prompt last answered, and what it answered.
    answered: Option<Answered>,
}

impl SilkKernel for AcpAgentKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let prompt = inputs.text(PROMPT_PORT)?;
        if prompt.is_empty() {
            cx.display(STATUS_CONTROL, json!(format!("{IDLE_STATUS} Wire a prompt to '{PROMPT_PORT}'.")));
            return Ok(quiet("none"));
        }
        let cwd = directory(inputs)?;
        let cwd_key = cwd.to_string_lossy().into_owned();
        let spec = spec_of(inputs)?;
        // A different agent is a different question: only the same prompt, the
        // same launch and the same directory answer with what already ran.
        if let Some(answered) = &self.answered {
            if answered.prompt == prompt && answered.cwd == cwd_key && answered.command == spec.command_line()
            {
                cx.display(
                    STATUS_CONTROL,
                    json!(format!("This prompt is answered already, in session {}.", answered.session)),
                );
                return Ok(body(
                    &answered.response,
                    &answered.session,
                    json!({"updates": 0, "stop_reason": "answered", "cached": true}),
                ));
            }
        }
        let timeout_s = controls::int(inputs, TIMEOUT_CONTROL, DEFAULT_TIMEOUT_S)?;
        if timeout_s < 1 {
            return Err(NodeError::new(format!(
                "'{TIMEOUT_CONTROL}' must be at least 1 second, got {timeout_s}"
            )));
        }
        let timeout = Duration::from_secs(timeout_s as u64);
        // The agent's questions are the inbox's: D59 lists them, D36 denies
        // when nobody answers, and the runtime owns both (§4.2).
        let runtime = cx.runtime_arc().cloned().ok_or_else(|| {
            NodeError::new(format!(
                "'{PROMPT_PORT}' needs Silk's runtime to ask who may answer an external agent's \
                 permissions, and this node was computed without one"
            ))
        })?;

        // 1. the child and its session, launched once and kept.
        let (client, session) = self.connection(cx, &spec, &cwd)?;
        cx.display(STATUS_CONTROL, json!(format!("Asking {} in session {session}...", spec.command_line())));

        // 2. the turn itself, inside the seam's one bridge.
        let collector = Arc::new(Collector::new());
        let sink: Arc<dyn UpdateSink> = collector.clone();
        let answers: Arc<dyn Answerer> = Arc::new(runtime.decisions.clone());
        let text = prompt.clone();
        let asking = client.clone();
        let turn_session = session.clone();
        let asked = cx.wait(ASKING, timeout + SLACK, async move {
            let prompt = Prompt::new(&turn_session, &text, answers).sink(sink).timeout(timeout);
            asking.prompt(prompt).await.map_err(|error| error.message)
        });
        let turn = match asked {
            // `wait` answered, but the turn did not: the child is either wedged
            // or gone, so the next evaluation launches a fresh one.
            Ok(Err(message)) => {
                self.live = None;
                cx.display(STATUS_CONTROL, json!(format!("The turn failed: {message}")));
                return Err(NodeError::new(message));
            }
            Err(error) => {
                self.live = None;
                cx.display(STATUS_CONTROL, json!(format!("The turn failed: {error}")));
                return Err(error);
            }
            Ok(Ok(turn)) => turn,
        };

        // 3. what it said, in the order it said it.
        let updates = collector.json();
        for update in &updates {
            cx.stream(EVENTS_PORT, update.clone());
        }
        let summary = json!({
            "updates": updates.len(),
            "stop_reason": turn.stop_name(),
            "cancelled": turn.cancelled(),
        });
        cx.stream(EVENTS_PORT, summary.clone());
        cx.display(STATUS_CONTROL, json!(status_line(&turn, updates.len())));
        self.answered = Some(Answered {
            prompt,
            cwd: cwd_key,
            command: spec.command_line(),
            response: turn.text.clone(),
            session: turn.session_id.clone(),
        });
        Ok(body(&turn.text, &turn.session_id, summary))
    }
}

impl AcpAgentKernel {
    /// The connection and session for *spec* in *cwd*, launching the agent when
    /// there is none or the command or the directory changed.
    fn connection(
        &mut self,
        cx: &mut SilkCx<'_>,
        spec: &AgentSpec,
        cwd: &Path,
    ) -> Result<(Arc<AcpClient>, String), NodeError> {
        let cwd_key = cwd.to_string_lossy().into_owned();
        let command = spec.command_line();
        let stale = match &self.live {
            Some(live) => live.cwd != cwd_key || live.command != command,
            None => true,
        };
        if stale {
            // Dropping the client is the teardown: the transport closes the
            // child's stdin, waits, and terminates it.
            self.live = None;
        } else if let Some(live) = &self.live {
            return Ok((live.client.clone(), live.session.clone()));
        }
        let launch = spec.clone();
        let connected = cx.wait(CONNECTING, LAUNCH_WAIT, async move {
            AcpClient::connect(launch).await.map_err(|error| error.message)
        })?;
        let client = match connected {
            Ok(client) => Arc::new(client),
            Err(message) => {
                cx.display(STATUS_CONTROL, json!(format!("Launch failed: {message}")));
                return Err(NodeError::new(message));
            }
        };
        let asking = client.clone();
        let where_ = cwd.to_path_buf();
        let opened = cx.wait(OPENING, LAUNCH_WAIT, async move {
            asking.new_session(&where_).await.map_err(|error| error.message)
        })?;
        let session = match opened {
            Ok(session) => session,
            Err(message) => {
                cx.display(STATUS_CONTROL, json!(format!("No session: {message}")));
                return Err(NodeError::new(message));
            }
        };
        self.live = Some(Live { client: client.clone(), session: session.clone(), cwd: cwd_key, command });
        Ok((client, session))
    }
}

impl std::fmt::Debug for AcpAgentKernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AcpAgentKernel")
            .field("session", &self.live.as_ref().map(|live| live.session.as_str()))
            .field("answered", &self.answered.as_ref().map(|answered| answered.prompt.as_str()))
            .finish()
    }
}

/// The spec the `command`, `args` and `env_passthrough` controls describe.
///
/// A blank `command` is Silk's own ACP server; blank `args` are *no* arguments
/// (the declaration's "acp" is what a person sees, and clearing it is how an
/// agent that takes none is launched).
pub fn spec_of(inputs: &PortValues) -> Result<AgentSpec, NodeError> {
    let command = controls::text_trimmed(inputs, COMMAND_CONTROL, DEFAULT_COMMAND)?;
    let command = if command.is_empty() { DEFAULT_COMMAND.to_string() } else { command };
    let args = controls::text_trimmed(inputs, ARGS_CONTROL, "")?;
    let passthrough = controls::text_trimmed(inputs, ENV_CONTROL, "")?;
    Ok(AgentSpec::new(command).args(args.split_whitespace()).passthrough(AgentSpec::names(&passthrough)))
}

/// The directory the session is opened in: the `cwd` control, or this process's.
fn directory(inputs: &PortValues) -> Result<PathBuf, NodeError> {
    let named = controls::text_trimmed(inputs, CWD_PORT, "")?;
    let cwd = if named.is_empty() {
        std::env::current_dir()
            .map_err(|error| NodeError::new(format!("this process has no directory: {error}")))?
    } else {
        PathBuf::from(&named)
    };
    if !cwd.is_dir() {
        return Err(NodeError::new(format!("'{CWD_PORT}' is '{}', which is not a directory", cwd.display())));
    }
    Ok(cwd)
}

/// The status line under the node: what the turn ended with, and how much of it
/// streamed.
fn status_line(turn: &Turn, updates: usize) -> String {
    let ending =
        if turn.cancelled() { "cancelled".to_string() } else { format!("ended ({})", turn.stop_name()) };
    let words = turn.text.split_whitespace().count();
    format!("Session {}: {ending} after {updates} updates, {words} words.", turn.session_id)
}

/// The node's three outputs.
fn body(response: &str, session: &str, events: Value) -> Outputs {
    Outputs::new()
        .with(RESPONSE_PORT, json!(response))
        .with(SESSION_PORT, json!(session))
        .with(EVENTS_PORT, events)
}

/// A node that has nothing to ask: no answer, no session, an empty summary.
fn quiet(stop: &str) -> Outputs {
    body("", "", json!({"updates": 0, "stop_reason": stop, "cancelled": false}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sinks::RecordingSink;
    use serde_json::json;

    #[test]
    fn the_declaration_is_the_kinds_own() {
        let declaration = parse_declaration(DECLARATION);
        assert_eq!(declaration["kind"], "silk.acp_agent");
        assert_eq!(declaration["native_kernel"], "silk.acp_agent");
        assert_eq!(declaration["ports"]["outputs"][0]["name"], "response");
        assert_eq!(declaration["ports"]["outputs"][1]["name"], "session_id");
        assert_eq!(declaration["ports"]["outputs"][2]["type"], "events", "the turn's stream events");
        let inputs: Vec<&str> = declaration["ports"]["inputs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|port| port["name"].as_str().unwrap())
            .collect();
        assert_eq!(inputs, ["prompt", "cwd", "command", "args", "env_passthrough", "timeout_s"]);
    }

    #[test]
    fn a_blank_command_is_silks_own_acp_server_and_blank_args_are_none() {
        let spec = spec_of(&PortValues::new()).unwrap();
        assert_eq!(spec.command, PathBuf::from(DEFAULT_COMMAND));
        assert!(spec.args.is_empty(), "clearing 'args' launches an agent that takes none");
        let spec = spec_of(
            &PortValues::new()
                .with(COMMAND_CONTROL, " npx ")
                .with(ARGS_CONTROL, " claude-code-acp  --flag ")
                .with(ENV_CONTROL, "ANTHROPIC_API_KEY, GH_TOKEN"),
        )
        .unwrap();
        assert_eq!(spec.command_line(), "npx claude-code-acp --flag");
        assert_eq!(spec.env_passthrough, ["ANTHROPIC_API_KEY", "GH_TOKEN"]);
        assert!(spec.env.is_empty(), "a name is inherited, never a value");
    }

    #[test]
    fn a_prompt_that_names_no_directory_uses_this_processes() {
        let cwd = directory(&PortValues::new()).unwrap();
        assert_eq!(cwd, std::env::current_dir().unwrap());
        let missing = std::env::temp_dir().join("silk-acp-agent-no-such-directory");
        let error =
            directory(&PortValues::new().with(CWD_PORT, missing.to_string_lossy().to_string())).unwrap_err();
        assert!(error.message.contains("is not a directory"), "{error}");
    }

    #[test]
    fn an_empty_prompt_asks_nothing_and_says_so() {
        let mut sink = RecordingSink::new();
        let mut kernel = AcpAgentKernel::default();
        let mut cx = SilkCx::detached("uid-1", &mut sink);
        let outputs = kernel.compute(&PortValues::new(), &mut cx).unwrap();
        assert_eq!(outputs.get(RESPONSE_PORT), Some(&json!("")));
        assert_eq!(outputs.get(SESSION_PORT), Some(&json!("")));
        assert_eq!(outputs.get(EVENTS_PORT).unwrap()["updates"], 0);
        assert!(sink.frames().iter().any(|frame| matches!(
            frame,
            crate::sinks::Frame::Display { name, .. } if name == STATUS_CONTROL
        )));
    }

    #[test]
    fn a_prompt_without_a_runtime_names_what_it_needs() {
        let mut sink = RecordingSink::new();
        let mut kernel = AcpAgentKernel::default();
        let mut cx = SilkCx::detached("uid-1", &mut sink);
        let error =
            kernel.compute(&PortValues::new().with(PROMPT_PORT, "write a note"), &mut cx).unwrap_err();
        assert!(error.message.contains("needs Silk's runtime"), "{error}");
    }

    #[test]
    fn a_timeout_of_zero_is_refused_before_anything_is_launched() {
        let mut sink = RecordingSink::new();
        let mut kernel = AcpAgentKernel::default();
        let mut cx = SilkCx::detached("uid-1", &mut sink);
        let error = kernel
            .compute(
                &PortValues::new()
                    .with(PROMPT_PORT, "hello")
                    .with(TIMEOUT_CONTROL, 0)
                    .with(CWD_PORT, std::env::temp_dir().to_string_lossy().to_string()),
                &mut cx,
            )
            .unwrap_err();
        assert!(error.message.contains("at least 1 second"), "{error}");
    }

    #[test]
    fn a_cancelled_turn_reads_as_cancelled() {
        let turn = Turn {
            session_id: "s1".into(),
            stop_reason: silk_acp::client::StopReason::Cancelled,
            text: "Thinking about it ".into(),
            updates: 3,
        };
        assert_eq!(turn.stop_name(), "cancelled");
        assert!(status_line(&turn, 3).contains("cancelled"), "{}", status_line(&turn, 3));
        let quiet = quiet("none");
        assert_eq!(quiet.get(EVENTS_PORT).unwrap()["stop_reason"], "none");
    }
}
