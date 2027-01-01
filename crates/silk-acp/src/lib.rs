// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! # silk-acp: Silk as an ACP agent (SILK_RUST_PLAN §14.1, M-S5)
//!
//! [`serve`] answers the Agent Client Protocol (v1) on any transport; the
//! `silk-cli acp` binary serves it on stdio, which is how Zed starts an
//! external agent.
//!
//! [`client::AcpClient`] is the other side of the same protocol (§20 M-S10): it
//! launches an external ACP agent on its stdio, shakes its hand, streams one
//! turn's `session/update`s and bridges the permissions it asks to a
//! [`silk_core::Answerer`]. `silk.acp_agent` is the graph node over it.
//!
//! | ACP | Silk |
//! |---|---|
//! | `initialize` | `loadSession: true`; text and resource-link prompts |
//! | `session/new {cwd}` | a transcript conversation in `<cwd>/.silk/session.okf`; the file tools over a sandbox of `cwd` (read/write, `.silk` blocked) |
//! | `session/prompt` | one [`AgentLoop`] run; its events become `session/update`s ([`updates`]) |
//! | `session/request_permission` | the run's [`Answerer`]: the client's option is `AllowOnce`, `AllowRun`, `AllowAlways` or a deny |
//! | `session/cancel` | `RunControl::request_stop(force = true)`; the prompt ends `cancelled` |
//! | `session/load` | `TranscriptLedger::build_context`, replayed as updates, then the run resumes from it |
//!
//! Each turn a run adds to the engine's history is appended to the
//! transcript when the run ends, so a cancelled run's partial answer is
//! kept as well.
//!
//! ## Where the resources come from
//!
//! Nothing here builds a manager (SILK_RUST_PLAN §4.1): the
//! [`SilkRuntime`] it is given owns the process's transcript ledger
//! registry, the tool catalog and the standing grants, so a prompt is one
//! more run in *that* process rather than a second set of file handles. The
//! run is registered in `runtime.runs`, which is what lets a teardown
//! force-stop an in-flight prompt.

pub mod client;
pub mod updates;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use agent_client_protocol::schema::ProtocolVersion;
use agent_client_protocol::v1::schema::{
    AgentCapabilities, CancelNotification, ContentBlock, Implementation, InitializeRequest,
    InitializeResponse, LoadSessionRequest, LoadSessionResponse, NewSessionRequest, NewSessionResponse,
    PermissionOption, PermissionOptionKind, PromptCapabilities, PromptRequest, PromptResponse,
    RequestPermissionOutcome, RequestPermissionRequest, SessionNotification, SessionUpdate, StopReason,
    ToolCallUpdate, ToolCallUpdateFields,
};
use agent_client_protocol::v1::ConnectionTo;
use agent_client_protocol::{Agent, Client, ConnectTo, Error};
use async_trait::async_trait;
use serde_json::Value as J;
use silk_core::limits::LimitKind;
use silk_core::{
    AgentEngine, AgentLoop, Answerer, ApprovalPolicy, Decision, DecisionRequest, DecisionScope, Message,
    RunControl, RunIds, RunInput, RunOutcome,
};
use silk_ledger::registry::LedgerKind;
use silk_ledger::transcript::{Links, TranscriptLedger};
use silk_runtime::runs::RunSpec;
use silk_runtime::SilkRuntime;
use silk_sandbox::{FileGrant, FileGrants, Mode, Sandbox};
use silk_wire::RunId;

use crate::updates::{kind_of, Updates};

/// Where a session keeps its transcript, inside its `cwd`.
pub const STATE_DIR: &str = ".silk";

/// Makes the engine for a session, given the turns it resumes from.
pub trait EngineFactory: Send + Sync {
    fn engine(&self, history: Vec<Message>) -> Result<Box<dyn AgentEngine>, String>;
}

impl<F> EngineFactory for F
where
    F: Fn(Vec<Message>) -> Result<Box<dyn AgentEngine>, String> + Send + Sync,
{
    fn engine(&self, history: Vec<Message>) -> Result<Box<dyn AgentEngine>, String> {
        self(history)
    }
}

pub struct AcpConfig {
    /// §4.1: the process's one runtime. Its ledger registry, tool catalog and
    /// grants are the ones a session uses; none of them is built here.
    pub runtime: Arc<SilkRuntime>,
    pub engines: Arc<dyn EngineFactory>,
    /// Which floors the client is asked about (`Load` always is).
    pub approval: ApprovalPolicy,
    pub max_rounds: u32,
    pub name: String,
}

impl AcpConfig {
    pub fn new(runtime: Arc<SilkRuntime>, engines: Arc<dyn EngineFactory>) -> Self {
        AcpConfig {
            runtime,
            engines,
            approval: ApprovalPolicy::standard(),
            max_rounds: silk_core::DEFAULT_MAX_ROUNDS,
            name: "silk".into(),
        }
    }
}

/// A session's run slot: the loop between prompts, the control while one
/// runs.
struct Slot {
    lp: Option<AgentLoop>,
    control: Option<RunControl>,
    /// History turns already in the transcript.
    persisted: usize,
}

struct Session {
    id: String,
    cwd: PathBuf,
    sandbox: Arc<Sandbox>,
    transcript: TranscriptLedger,
    slot: Mutex<Slot>,
}

struct Server {
    cfg: AcpConfig,
    sessions: Mutex<HashMap<String, Arc<Session>>>,
}

fn invalid(message: impl Into<String>) -> Error {
    Error::invalid_params().data(J::String(message.into()))
}

fn internal(message: impl std::fmt::Display) -> Error {
    Error::internal_error().data(J::String(message.to_string()))
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The prompt as the model reads it: text, and resource links as links.
pub fn prompt_text(blocks: &[ContentBlock]) -> String {
    let parts: Vec<String> = blocks
        .iter()
        .filter_map(|b| match b {
            ContentBlock::Text(t) => Some(t.text.clone()),
            ContentBlock::ResourceLink(l) => Some(format!("[{}]({})", l.name, l.uri)),
            _ => None,
        })
        .collect();
    parts.join("\n")
}

/// How a run's ending reads in ACP.
pub fn stop_reason(outcome: &RunOutcome) -> Result<StopReason, String> {
    Ok(match outcome {
        RunOutcome::Final { .. } | RunOutcome::SignoffParked { .. } | RunOutcome::OutputInvalid { .. } => {
            StopReason::EndTurn
        }
        RunOutcome::Stopped { .. } => StopReason::Cancelled,
        RunOutcome::RoundsExhausted { .. } => StopReason::MaxTurnRequests,
        RunOutcome::UsageLimit { limit: LimitKind::InputTokens | LimitKind::OutputTokens } => {
            StopReason::MaxTokens
        }
        RunOutcome::UsageLimit { .. } => StopReason::MaxTurnRequests,
        RunOutcome::ModelError { message, .. } => return Err(message.clone()),
    })
}

/// The run's decisions, answered by the ACP client.
struct ClientAnswerer {
    cx: ConnectionTo<Client>,
    session: String,
}

pub const ALLOW_ONCE: &str = "allow_once";
pub const ALLOW_RUN: &str = "allow_run";
pub const ALLOW_ALWAYS: &str = "allow_always";
pub const REJECT: &str = "reject";

/// The options a permission request offers, in order.
pub fn permission_options() -> Vec<PermissionOption> {
    vec![
        PermissionOption::new(ALLOW_ONCE, "Allow once", PermissionOptionKind::AllowOnce),
        PermissionOption::new(ALLOW_RUN, "Allow for this prompt", PermissionOptionKind::AllowOnce),
        PermissionOption::new(ALLOW_ALWAYS, "Always allow", PermissionOptionKind::AllowAlways),
        PermissionOption::new(REJECT, "Reject", PermissionOptionKind::RejectOnce),
    ]
}

#[async_trait]
impl Answerer for ClientAnswerer {
    async fn answer(&self, request: &DecisionRequest) -> Decision {
        let fields = ToolCallUpdateFields::new()
            .title(format!("Allow '{}' (risk {})? {}", request.tool, request.risk, request.args_preview))
            .kind(kind_of(&request.tool));
        let ask = RequestPermissionRequest::new(
            self.session.clone(),
            ToolCallUpdate::new(request.call_id.clone(), fields),
            permission_options(),
        );
        match self.cx.send_request(ask).block_task().await {
            Ok(r) => match r.outcome {
                RequestPermissionOutcome::Selected(s) => match &*s.option_id.0 {
                    ALLOW_ONCE => Decision::AllowOnce,
                    ALLOW_RUN => Decision::AllowRun,
                    ALLOW_ALWAYS => Decision::AllowAlways,
                    REJECT => Decision::deny("the user rejected it"),
                    other => Decision::deny(&format!("unknown option '{other}'")),
                },
                RequestPermissionOutcome::Cancelled => Decision::deny("the prompt was cancelled"),
                _ => Decision::deny("no answer the agent understands"),
            },
            Err(e) => Decision::deny(&format!("the client did not answer: {e}")),
        }
    }

    fn actor(&self) -> String {
        "acp-client".into()
    }
}

impl Server {
    fn session(&self, id: &str) -> Result<Arc<Session>, Error> {
        lock(&self.sessions).get(id).cloned().ok_or_else(|| invalid(format!("no session '{id}'")))
    }

    /// Open `cwd`'s session `conv` (a new one when `None`), and the turns
    /// it resumes from.
    async fn open(&self, cwd: &Path, conv: Option<&str>) -> Result<(Arc<Session>, Vec<Message>), Error> {
        if !cwd.is_absolute() || !cwd.is_dir() {
            return Err(invalid(format!("cwd '{}' must be an absolute path to a directory", cwd.display())));
        }
        let state = cwd.join(STATE_DIR);
        // §4.2: the process's one ledger registry, so two sessions — and a
        // later Weave node — share one handle per file rather than opening it
        // twice. The session database's folder is created only once the server
        // is known to start (D4: with no `okf`, nothing is written).
        let path = LedgerKind::Transcript.path_in(cwd);
        let transcript =
            TranscriptLedger::open_at(&self.cfg.runtime.ledgers, &path).await.map_err(internal)?;
        let (id, history) = match conv {
            None => (transcript.create("acp session", &self.cfg.name).await.map_err(internal)?, Vec::new()),
            Some(id) => {
                if transcript.head(id, None).await.map_err(internal)?.is_none() {
                    return Err(invalid(format!("no session '{id}' in {}", state.display())));
                }
                let turns = transcript.build_context(id, None).await.map_err(internal)?;
                let history = turns
                    .into_iter()
                    .map(|p| serde_json::from_value::<Message>(J::Object(p)))
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|e| internal(format!("a stored turn does not read back: {e}")))?;
                (id.to_string(), history)
            }
        };
        let grants = FileGrants {
            root: String::new(),
            roots: vec![],
            entries: vec![
                FileGrant::new(cwd.to_string_lossy(), Mode::ReadWrite),
                FileGrant::new(state.to_string_lossy(), Mode::Blocked),
            ],
        };
        let sandbox = Arc::new(Sandbox::with_grants(cwd, &grants).map_err(invalid)?);
        // §9: the catalog's tools and the process's standing grants (D35), from
        // the runtime rather than from a factory of this crate's own. A runtime
        // on its way out refuses to build one, and that is an error response,
        // not a panic.
        let tools = self.cfg.runtime.toolbox(sandbox.clone(), self.cfg.approval.clone()).map_err(internal)?;
        let engine = self.cfg.engines.engine(history.clone()).map_err(internal)?;
        let lp = AgentLoop::new(engine).tools(Arc::new(tools)).max_rounds(self.cfg.max_rounds);
        let persisted = lp.engine.history().len();
        let session = Arc::new(Session {
            id: id.clone(),
            cwd: cwd.to_path_buf(),
            sandbox,
            transcript,
            slot: Mutex::new(Slot { lp: Some(lp), control: None, persisted }),
        });
        lock(&self.sessions).insert(id, session.clone());
        Ok((session, history))
    }

    async fn prompt(&self, req: PromptRequest, cx: ConnectionTo<Client>) -> Result<PromptResponse, Error> {
        let s = self.session(&req.session_id.0)?;
        let text = prompt_text(&req.prompt);
        let run_id = RunId::new(format!("acp-{}", DecisionScope::next_id()));
        let (lp, persisted) = {
            let mut slot = lock(&s.slot);
            let lp = slot.lp.take().ok_or_else(|| invalid("a prompt is already running in this session"))?;
            (lp, slot.persisted)
        };
        // §4.2: the run is in the process's registry before anything runs, so a
        // teardown force-stops it (§4.4) and a status line can see it. The
        // control is the registry's and reaches the loop through `spawn`: this
        // crate never makes one, which is why a cancel cannot miss. A runtime
        // that is already shutting down refuses (finding the run too late to
        // stop it is exactly what step 1 cannot recover from), so the slot goes
        // back and the client gets an error.
        let run = match self.cfg.runtime.runs.start(RunSpec::new(run_id.clone()).agent(self.cfg.name.clone()))
        {
            Ok(run) => run,
            Err(e) => {
                lock(&s.slot).lp = Some(lp);
                return Err(internal(e));
            }
        };
        lock(&s.slot).control = Some(run.control().clone());
        let lp = lp
            .decisions(DecisionScope::new(Arc::new(ClientAnswerer { cx: cx.clone(), session: s.id.clone() })))
            .ids(RunIds {
                run_id: run_id.clone(),
                agent: self.cfg.name.clone(),
                agent_id: s.id.clone(),
                worker: None,
            });

        let (task, mut events) = run.spawn(lp, RunInput::text(text));
        let mut updates = Updates::new(s.sandbox.clone());
        while let Some(ev) = events.recv().await {
            for u in updates.update(&ev.event) {
                if cx.send_notification(SessionNotification::new(s.id.clone(), u)).is_err() {
                    task.control().request_stop(true);
                }
            }
        }
        let joined = task.wait().await;
        lock(&s.slot).control = None;
        let (lp, outcome) =
            joined.map_err(|e| internal(format!("the run failed: {e}; start a new session")))?;

        let history = lp.engine.history().to_vec();
        let mut kept = persisted.min(history.len());
        for m in &history[kept..] {
            let J::Object(p) = serde_json::to_value(m).map_err(internal)? else { continue };
            let links = Links { run_id: Some(run_id.as_str()), files: &[] };
            if let Err(e) = s.transcript.append(&s.id, p, links).await {
                lock(&s.slot).lp = Some(lp);
                return Err(internal(format!("the transcript could not be written: {e}")));
            }
            kept += 1;
        }
        {
            let mut slot = lock(&s.slot);
            slot.lp = Some(lp);
            slot.persisted = kept;
        }
        let reason = stop_reason(&outcome).map_err(internal)?;
        Ok(PromptResponse::new(reason))
    }

    fn cancel(&self, n: &CancelNotification) {
        if let Ok(s) = self.session(&n.session_id.0) {
            if let Some(c) = &lock(&s.slot).control {
                c.request_stop(true);
            }
        }
    }

    async fn load(
        &self,
        req: LoadSessionRequest,
        cx: &ConnectionTo<Client>,
    ) -> Result<LoadSessionResponse, Error> {
        let id = req.session_id.0.to_string();
        if let Ok(open) = self.session(&id) {
            if open.cwd != req.cwd {
                return Err(invalid(format!("session '{id}' is open in {}", open.cwd.display())));
            }
            if lock(&open.slot).lp.is_none() {
                return Err(invalid("a prompt is running in this session"));
            }
            lock(&self.sessions).remove(&id);
        }
        let (s, history) = self.open(&req.cwd, Some(&id)).await?;
        for m in &history {
            for u in updates::replay(m) {
                cx.send_notification(SessionNotification::new(s.id.clone(), u))?;
            }
        }
        Ok(LoadSessionResponse::new())
    }
}

fn initialize(req: &InitializeRequest) -> InitializeResponse {
    let _ = req;
    InitializeResponse::new(ProtocolVersion::V1)
        .agent_capabilities(
            AgentCapabilities::new().load_session(true).prompt_capabilities(PromptCapabilities::new()),
        )
        .agent_info(Implementation::new("silk", env!("CARGO_PKG_VERSION")).title("Silk"))
}

/// Serve ACP on `transport` until the client closes it.
pub async fn serve(cfg: AcpConfig, transport: impl ConnectTo<Agent> + 'static) -> Result<(), Error> {
    let server = Arc::new(Server { cfg, sessions: Mutex::default() });
    let (s_new, s_prompt, s_cancel, s_load) = (server.clone(), server.clone(), server.clone(), server);
    Agent
        .v1()
        .name("silk")
        .on_receive_request(
            async move |req: InitializeRequest, responder, _cx| responder.respond(initialize(&req)),
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            async move |req: NewSessionRequest, responder, _cx| {
                let opened = s_new.open(&req.cwd, None).await;
                responder.respond_with_result(opened.map(|(s, _)| NewSessionResponse::new(s.id.clone())))
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            async move |req: PromptRequest, responder, cx: ConnectionTo<Client>| {
                let server = s_prompt.clone();
                cx.clone().spawn(async move { responder.respond_with_result(server.prompt(req, cx).await) })
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            async move |req: LoadSessionRequest, responder, cx: ConnectionTo<Client>| {
                let server = s_load.clone();
                cx.clone().spawn(async move {
                    let loaded = server.load(req, &cx).await;
                    responder.respond_with_result(loaded)
                })
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_notification(
            async move |n: CancelNotification, _cx| {
                s_cancel.cancel(&n);
                Ok(())
            },
            agent_client_protocol::on_receive_notification!(),
        )
        .connect_to(transport)
        .await
}

/// The session updates a client saw, for tests and `silk-cli`.
pub fn update_text(u: &SessionUpdate) -> Option<String> {
    match u {
        SessionUpdate::AgentMessageChunk(c) | SessionUpdate::UserMessageChunk(c) => match &c.content {
            ContentBlock::Text(t) => Some(t.text.clone()),
            _ => None,
        },
        _ => None,
    }
}
