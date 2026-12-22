// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The `weave-agent-ui/1` methods under `silk.*` (OKFGRAPH plan §9.3), and the
//! live view that feeds the agent surfaces while a run streams.
//!
//! | method | Silk source |
//! |---|---|
//! | `silk.history.page` | the node's transcript ledger (`ledger_root` + `ledger_conv_id` in its state), else its in-memory history |
//! | `silk.blob.get` | the plugin's blob store, then the ledger blob a page named (≤ 256 KiB per call) |
//! | `silk.prompt.submit` | the live run's queue, else the agent's `run` pulse |
//! | `silk.prompt.cancel` | the live run's stop |
//! | `silk.decision.list` / `silk.decision.resolve` | the runtime's decision registry |
//! | `silk.run.list` / `silk.run.action` | the resident agent nodes and the run registry |
//! | `silk.grant.list` / `silk.grant.set` | standing grants and pins |
//!
//! Every value is mapped from Silk's wire types to `weave_contracts::agent_ui`'s:
//! a body over the inline limit becomes a [`BlobRef`] whose preview is one
//! `blob_get {hash, offset: 0, len: 4096}`, cached by hash
//! ([`silk_ledger::PreviewCache`]).
//!
//! [`AgentUiView`] sits between an agent's coalescer and its frame target:
//! streamed chat text is mirrored onto the `transcript` port, each tool call and
//! result becomes a transcript entry, and a decision request republishes the
//! node's pending list on the `decisions` display.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use serde_json::{json, Value as J};
use silk_ledger::{LedgerKind, PreviewCache};
use silk_nodes::{ActionOutcome, DetachedLive, SilkCx};
use silk_runtime::SilkRuntime;
use silk_wire::NodeUid;
use weave_contracts::agent_ui::{
    self as ui, Ack, BlobChunk, BlobGet, BlobHash, BlobRef, Content, DecisionList, DecisionListParams,
    DecisionResolve, DecisionsEvent, Entry, EntryBody, GrantKind, GrantList, GrantListParams, GrantRow,
    GrantSet, HistoryPage, HistoryPageParams, Method, PromptCancel, PromptSubmit, QueueItem, QueueMode, Role,
    RunAction, RunActionParams, RunList, RunListParams, RunRow, RunState, SubmitMode, Submitted,
    TranscriptEvent, Verdict, WorkerItem, WorkerState,
};

use crate::blobs::BlobStore;
use crate::channel::ControlChannel;
use crate::control::{self, RunRequest};
use crate::live::{LiveTarget, RecordingLive, CHAT};
use crate::nodes::{state_text, Nodes, SilkNode};
use crate::out::Out;
use crate::rpc::{parse, reply, wait, RpcError};

/// Maximum hash → ledger-path entries retained by [`AgentUi::homes`].
const HOMES_LIMIT: usize = 1024;

#[derive(Debug)]
struct HomeCache {
    limit: usize,
    map: HashMap<String, String>,
    order: VecDeque<String>,
}

impl HomeCache {
    fn new(limit: usize) -> Self {
        HomeCache { limit: limit.max(1), map: HashMap::new(), order: VecDeque::new() }
    }

    fn insert(&mut self, hash: String, path: String) {
        if let Some(existing) = self.map.get_mut(&hash) {
            *existing = path;
            return;
        }
        while self.map.len() >= self.limit {
            if let Some(oldest) = self.order.pop_front() {
                self.map.remove(&oldest);
            } else {
                break;
            }
        }
        self.order.push_back(hash.clone());
        self.map.insert(hash, path);
    }

    fn get(&self, hash: &str) -> Option<&str> {
        self.map.get(hash).map(String::as_str)
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.map.len()
    }
}

/// What the agent-ui methods read.
pub struct AgentUi {
    pub runtime: Arc<SilkRuntime>,
    pub nodes: Arc<Nodes>,
    pub blobs: Arc<BlobStore>,
    pub previews: Arc<PreviewCache>,
    /// Where a ledger blob a page named lives: hash → ledger path (bounded FIFO).
    homes: Mutex<HomeCache>,
    /// The host, for `node.trigger` when a real document `$uid` is known.
    pub channel: Option<Arc<ControlChannel>>,
    /// The protocol frame writer, for emitting `set_state` when `pulse_run`
    /// mutates kernel state outside a compute.
    pub out: Option<Out>,
}

impl AgentUi {
    /// The methods over *runtime* and *nodes*.
    pub fn new(runtime: Arc<SilkRuntime>, nodes: Arc<Nodes>, blobs: Arc<BlobStore>) -> Self {
        AgentUi {
            runtime,
            nodes,
            blobs,
            previews: Arc::new(PreviewCache::new()),
            homes: Mutex::new(HomeCache::new(HOMES_LIMIT)),
            channel: None,
            out: None,
        }
    }

    /// These methods, able to ask the host to evaluate a node.
    pub fn with_channel(mut self, channel: Arc<ControlChannel>) -> Self {
        self.channel = Some(channel);
        self
    }

    /// These methods, able to emit `set_state` frames to the host.
    pub fn with_out(mut self, out: Out) -> Self {
        self.out = Some(out);
        self
    }

    /// Answer `silk.<method>` when it is a weave-agent-ui method; `None` when
    /// it is not one.
    pub fn call(&self, method: &str, params: &J) -> Option<Result<J, RpcError>> {
        let method = Method::from_qualified(control::NAMESPACE, &format!("{}.{method}", control::NAMESPACE))?;
        let name = method.qualified(control::NAMESPACE);
        Some(match method {
            Method::HistoryPage => {
                parse(&name, params).and_then(|p| self.history_page(p)).and_then(|r| reply(&r))
            }
            Method::BlobGet => parse(&name, params).and_then(|p| self.blob_get(p)).and_then(|r| reply(&r)),
            Method::PromptSubmit => {
                parse(&name, params).and_then(|p| self.prompt_submit(p)).and_then(|r| reply(&r))
            }
            Method::PromptCancel => {
                parse(&name, params).and_then(|p| self.prompt_cancel(p)).and_then(|r| reply(&r))
            }
            Method::DecisionList => {
                parse(&name, params).and_then(|p| self.decision_list(p)).and_then(|r| reply(&r))
            }
            Method::DecisionResolve => {
                parse(&name, params).and_then(|p| self.decision_resolve(p)).and_then(|r| reply(&r))
            }
            Method::RunList => parse(&name, params).and_then(|p| self.run_list(p)).and_then(|r| reply(&r)),
            Method::RunAction => {
                parse(&name, params).and_then(|p| self.run_action(p)).and_then(|r| reply(&r))
            }
            Method::GrantList => {
                parse(&name, params).and_then(|p| self.grant_list(p)).and_then(|r| reply(&r))
            }
            Method::GrantSet => parse(&name, params).and_then(|p| self.grant_set(p)).and_then(|r| reply(&r)),
        })
    }

    fn node(&self, uid: &str) -> Result<Arc<SilkNode>, RpcError> {
        self.nodes
            .by_uid(uid)
            .ok_or_else(|| RpcError::new(RpcError::NOT_FOUND, format!("no Silk node {uid:?}")))
    }

    fn store(&self) -> impl FnOnce(&[u8]) -> BlobHash + '_ {
        move |bytes| self.blobs.put(bytes)
    }

    // ── transcript ───────────────────────────────────────────────────────

    /// `silk.history.page`: up to 50 entries before `before`, newest last.
    pub fn history_page(&self, params: HistoryPageParams) -> Result<HistoryPage, RpcError> {
        let node = self.node(&params.uid)?;
        let state = node.state();
        let root = state.get("ledger_root").and_then(J::as_str).filter(|r| !r.is_empty()).map(str::to_string);
        let conv = params.session.clone().or_else(|| {
            state.get("ledger_conv_id").and_then(J::as_str).filter(|c| !c.is_empty()).map(str::to_string)
        });
        let (session, entries) = match (root, conv) {
            (Some(root), Some(conv)) => {
                let path = LedgerKind::Transcript.path_in(&root).display().to_string();
                (conv.clone(), self.ledger_entries(&path, &conv)?)
            }
            _ => {
                let history = state.get("history").and_then(J::as_array).cloned().unwrap_or_default();
                let mut entries = Vec::new();
                for (i, message) in history.iter().enumerate() {
                    entries.extend(self.message_entries(&format!("h{i}"), None, message, None));
                }
                let session = state.get("conv_id").and_then(J::as_str).unwrap_or("memory").to_string();
                (session, entries)
            }
        };
        page(session, entries, params.before.as_deref(), params.limit)
    }

    fn ledger_entries(&self, path: &str, conv: &str) -> Result<Vec<Entry>, RpcError> {
        let ledger = control::open_ledger(&self.runtime, path)?;
        let reading = Arc::clone(&ledger);
        let conv_id = conv.to_string();
        let rows =
            wait(
                self.runtime.handle(),
                "the transcript path",
                async move { reading.path(&conv_id, None).await },
            )?
            .map_err(|e| RpcError::new(RpcError::REFUSED, e.to_string()))?;
        let mut entries = Vec::new();
        for row in rows {
            let message = J::Object(row.message.clone());
            let blob = match message.get("content_blob").and_then(J::as_str) {
                Some(hash) => Some(self.ledger_blob(&ledger, path, hash, &message)?),
                None => None,
            };
            entries.extend(self.message_entries(&row.id, Some(row.at.clone()), &message, blob));
        }
        Ok(entries)
    }

    /// An offloaded body as a [`BlobRef`]: its preview from the cache, or one
    /// 4 KiB read through the ledger.
    fn ledger_blob(
        &self,
        ledger: &Arc<silk_ledger::TranscriptLedger>,
        path: &str,
        hash: &str,
        message: &J,
    ) -> Result<Content, RpcError> {
        let blob = BlobHash::parse(hash).map_err(|e| RpcError::internal(e.to_string()))?;
        self.homes.lock().unwrap_or_else(|e| e.into_inner()).insert(hash.to_string(), path.to_string());
        let (previews, source, key) = (Arc::clone(&self.previews), Arc::clone(ledger), hash.to_string());
        let (preview, size) = wait(self.runtime.handle(), "a blob preview", async move {
            previews.preview(source.as_ref(), &key).await
        })?
        .map_err(|e| RpcError::new(RpcError::UNKNOWN_BLOB, e.to_string()))?;
        let size = message.get("content_size").and_then(J::as_u64).unwrap_or(size);
        let mime = match message.get("content") {
            Some(J::String(_)) | None => "text/plain",
            Some(_) => "application/json",
        };
        Ok(Content::Blob(BlobRef { preview, size, mime: mime.to_string(), blob }))
    }

    /// One silk-core message as transcript entries: the message itself, and
    /// one entry per tool call an assistant turn made.
    fn message_entries(
        &self,
        id: &str,
        at: Option<String>,
        message: &J,
        blob: Option<Content>,
    ) -> Vec<Entry> {
        let role = match message.get("role").and_then(J::as_str).unwrap_or("assistant") {
            "user" => Role::User,
            "system" => Role::System,
            "tool" => Role::Tool,
            _ => Role::Assistant,
        };
        let content = blob.unwrap_or_else(|| match message.get("content") {
            Some(J::String(text)) => Content::for_text(text, "text/plain", self.store()),
            Some(J::Null) | None => Content::inline(""),
            Some(other) => Content::for_text(&other.to_string(), "application/json", self.store()),
        });
        let mut out = Vec::new();
        if role == Role::Tool {
            out.push(Entry {
                id: id.to_string(),
                role,
                at,
                body: EntryBody::ToolResult {
                    call: message.get("tool_call_id").and_then(J::as_str).unwrap_or_default().to_string(),
                    tool: message.get("name").and_then(J::as_str).unwrap_or_default().to_string(),
                    is_error: false,
                    content,
                },
            });
            return out;
        }
        let calls = message.get("tool_calls").and_then(J::as_array).cloned().unwrap_or_default();
        if !content.shown().is_empty() || calls.is_empty() {
            out.push(Entry {
                id: id.to_string(),
                role,
                at: at.clone(),
                body: EntryBody::Message { content, citations: Vec::new() },
            });
        }
        for (i, call) in calls.iter().enumerate() {
            let args = call.get("tool_args").cloned().unwrap_or_else(|| json!({}));
            out.push(Entry {
                id: format!("{id}#call{i}"),
                role: Role::Assistant,
                at: at.clone(),
                body: EntryBody::ToolCall {
                    call: call.get("call_id").and_then(J::as_str).unwrap_or_default().to_string(),
                    tool: call.get("tool_name").and_then(J::as_str).unwrap_or_default().to_string(),
                    args: Content::for_text(&args.to_string(), "application/json", self.store()),
                },
            });
        }
        out
    }

    /// `silk.blob.get`: one range of at most 256 KiB.
    pub fn blob_get(&self, params: BlobGet) -> Result<BlobChunk, RpcError> {
        params.check().map_err(|e| RpcError::new(RpcError::LIMIT, e.to_string()))?;
        let hash = params.hash.as_str().to_string();
        if let Some(bytes) = self.blobs.get(&hash) {
            let size = bytes.len() as u64;
            if params.offset > size {
                return Err(RpcError::new(
                    RpcError::LIMIT,
                    format!("offset {} is past the blob's {size} bytes", params.offset),
                ));
            }
            let end = (params.offset + params.len).min(size);
            return Ok(BlobChunk::new(
                params.hash,
                params.offset,
                size,
                &bytes[params.offset as usize..end as usize],
            ));
        }
        let home = self.homes.lock().unwrap_or_else(|e| e.into_inner()).get(&hash).map(str::to_string);
        let Some(path) = home else {
            return Err(RpcError::new(RpcError::UNKNOWN_BLOB, format!("no blob {hash}")));
        };
        let ledger = control::open_ledger(&self.runtime, &path)?;
        let (offset, len) = (params.offset, params.len);
        let range = wait(self.runtime.handle(), "a blob range", async move {
            silk_ledger::BlobRange::blob_range(ledger.as_ref(), &hash, offset, len).await
        })?
        .map_err(|e| RpcError::new(RpcError::UNKNOWN_BLOB, e.to_string()))?;
        let bytes = &range.bytes[..range.bytes.len().min(params.len as usize)];
        Ok(BlobChunk::new(
            params.hash,
            params.offset,
            range.size.max(params.offset + bytes.len() as u64),
            bytes,
        ))
    }

    // ── composer ─────────────────────────────────────────────────────────

    /// `silk.prompt.submit`: into the live run's queue, or the agent's next run.
    pub fn prompt_submit(&self, params: PromptSubmit) -> Result<Submitted, RpcError> {
        let node = self.node(&params.uid)?;
        let mut text = params.text.clone();
        for attachment in &params.attachments {
            text.push_str(&format!("\n\n[{}]\n{}", attachment.name, attachment.content.shown()));
        }
        if text.trim().is_empty() {
            return Err(RpcError::params("silk.prompt.submit needs text"));
        }
        let mode = match params.mode {
            SubmitMode::Send | SubmitMode::Queue => silk_core::Mode::Queue,
            SubmitMode::Steer => silk_core::Mode::Steer,
            SubmitMode::Interrupt => silk_core::Mode::Interrupt,
        };
        let runs = self.runtime.runs.by_node(&NodeUid::from(node.uid.as_str()));
        if let Some(run) = runs.first() {
            let item = run.control().post(&text, mode);
            return Ok(Submitted {
                run: Some(run.run_id().to_string()),
                queued: item.map(|id| id.to_string()),
            });
        }
        let outcome = self.pulse_run(&node, json!({"text": text, "mode": mode.as_str()}))?;
        if outcome == ActionOutcome::Reevaluate {
            if let Some(doc_uid) = node.doc_uid() {
                self.trigger(doc_uid)?;
            }
        }
        Ok(Submitted { run: None, queued: Some("next".to_string()) })
    }

    fn pulse_run(&self, node: &SilkNode, payload: J) -> Result<ActionOutcome, RpcError> {
        let mut slot = node.kernel();
        let mut sink = RecordingLive::default();
        let uid = node.uid.clone();
        let mut cx = SilkCx::new(&self.runtime, &uid, &mut sink);
        let outcome = slot
            .kernel
            .on_pulse(silk_nodes::kinds::agent::RUN_PORT, &payload, &mut cx)
            .map_err(|e| RpcError::new(RpcError::REFUSED, e.message))?;
        let now = state_text(slot.kernel.as_ref());
        if now != slot.host_state {
            if let (Some(out), Some(text)) = (&self.out, &now) {
                let frame = json!({"op": "set_state", "instance": node.instance, "state": text});
                if out.send(&frame, &[]) {
                    slot.host_state = now;
                }
            }
        }
        Ok(outcome)
    }

    /// Ask the host to evaluate document node *doc_uid*. Only called when the
    /// host supplied a real `$uid` (never with the numeric plugin instance id).
    fn trigger(&self, doc_uid: &str) -> Result<(), RpcError> {
        let Some(channel) = &self.channel else { return Ok(()) };
        channel.call("node.trigger", json!({"uid": doc_uid})).map(|_| ()).map_err(|error| {
            eprintln!("silk-weave: node.trigger({doc_uid:?}) failed: {error}");
            RpcError::new(error.code.unwrap_or(RpcError::INTERNAL), format!("node.trigger failed: {error}"))
        })
    }

    /// `silk.prompt.cancel`: stop the live run (soft unless `force`).
    pub fn prompt_cancel(&self, params: PromptCancel) -> Result<Ack, RpcError> {
        if let Some(control) = control::control_of(&self.runtime, &params.uid) {
            control.request_stop(params.force);
        }
        Ok(Ack {})
    }

    // ── decisions ────────────────────────────────────────────────────────

    /// The open decisions, as the contract's rows; only *uid*'s when given.
    pub fn decisions(&self, uid: Option<&str>) -> Vec<ui::DecisionRequest> {
        decisions_of(&self.runtime, &self.blobs, uid)
    }

    /// `silk.decision.list`.
    pub fn decision_list(&self, params: DecisionListParams) -> Result<DecisionList, RpcError> {
        Ok(DecisionList { decisions: self.decisions(params.uid.as_deref()) })
    }

    /// `silk.decision.resolve`, then the owner's `decisions` display again.
    pub fn decision_resolve(&self, params: DecisionResolve) -> Result<Ack, RpcError> {
        let owner = self
            .runtime
            .decisions
            .list()
            .into_iter()
            .find(|request| request.id == params.id)
            .map(|request| control::decision_owner(&self.runtime, &request).0);
        let decision = match params.verdict {
            Verdict::Allow => silk_core::Decision::AllowOnce,
            Verdict::AllowRun => silk_core::Decision::AllowRun,
            Verdict::Always => silk_core::Decision::AllowAlways,
            Verdict::Deny => silk_core::Decision::Deny { reason: params.note.clone() },
        };
        if !self.runtime.decisions.answer(&params.id, decision) {
            return Err(RpcError::new(
                RpcError::NOT_FOUND,
                format!("decision {} is no longer open", params.id),
            ));
        }
        if let Some(uid) = owner {
            if let Some(node) = self.nodes.by_uid(&uid) {
                let (coalescer, view) = {
                    let live = node.live();
                    (live.coalescer.clone(), live.view.clone())
                };
                if coalescer.is_some() || view.is_some() {
                    let event = DecisionsEvent { uid: uid.clone(), pending: self.decisions(Some(&uid)) };
                    let payload = serde_json::to_value(&event).unwrap_or(J::Null);
                    // Go through the coalescer when live so buffered chat text
                    // flushes strictly before this decisions frame.
                    if let Some(coalescer) = coalescer {
                        coalescer.display(ui::DECISIONS_DISPLAY, payload);
                    } else if let Some(view) = view {
                        view.display(ui::DECISIONS_DISPLAY, payload);
                    }
                }
            }
        }
        Ok(Ack {})
    }

    // ── run queue ────────────────────────────────────────────────────────

    /// `silk.run.list`: every resident agent node, and every run.
    pub fn run_list(&self, params: RunListParams) -> Result<RunList, RpcError> {
        let mut rows: Vec<RunRow> = Vec::new();
        let mut nodes = self.nodes.all();
        nodes.sort_by_key(|node| node.instance);
        for node in nodes.iter().filter(|node| crate::kinds::is_agent_kind(&node.kind)) {
            rows.push(self.run_row(&node.uid, &node.kind));
        }
        for run in self.runtime.runs.list() {
            let snapshot = run.snapshot();
            let uid = snapshot.node.clone().unwrap_or_else(|| snapshot.run_id.clone());
            if !rows.iter().any(|row| row.uid == uid) {
                rows.push(self.run_row(&uid, &snapshot.agent));
            }
        }
        if let Some(uid) = &params.uid {
            rows.retain(|row| &row.uid == uid);
        }
        Ok(RunList { runs: rows })
    }

    fn run_row(&self, uid: &str, label: &str) -> RunRow {
        let runs = self.runtime.runs.by_node(&NodeUid::from(uid));
        let Some(run) = runs.first() else {
            return RunRow {
                uid: uid.to_string(),
                label: label.to_string(),
                state: RunState::Idle,
                run: None,
                queue: Vec::new(),
                workers: Vec::new(),
                outcome: None,
            };
        };
        let control = run.control();
        let snapshot = run.snapshot();
        let waiting = !self.decisions(Some(uid)).is_empty();
        let state = if snapshot.stop_level != silk_core::StopLevel::default() {
            RunState::Stopping
        } else if waiting {
            RunState::Waiting
        } else {
            RunState::Running
        };
        let queue = control
            .pending()
            .iter()
            .map(|item| QueueItem {
                id: item.id.to_string(),
                text: item.text.clone(),
                mode: match item.mode {
                    silk_core::Mode::Queue => QueueMode::Queue,
                    silk_core::Mode::Steer => QueueMode::Steer,
                    silk_core::Mode::Interrupt => QueueMode::Interrupt,
                },
            })
            .collect();
        let workers = control
            .children()
            .iter()
            .map(|child| WorkerItem {
                id: child.label().to_string(),
                label: child.label().to_string(),
                state: if child.stop_level() == silk_core::StopLevel::default() {
                    WorkerState::Running
                } else {
                    WorkerState::Stopped
                },
            })
            .collect();
        let label = if snapshot.agent.is_empty() { label.to_string() } else { snapshot.agent.clone() };
        RunRow {
            uid: uid.to_string(),
            label,
            state,
            run: Some(snapshot.run_id),
            queue,
            workers,
            outcome: None,
        }
    }

    /// `silk.run.action`: a run command, or a send that starts the next run.
    pub fn run_action(&self, params: RunActionParams) -> Result<Ack, RpcError> {
        let item = |id: &str| -> Result<u64, RpcError> {
            id.parse().map_err(|_| RpcError::params(format!("{id:?} is not a queue item id")))
        };
        let mode = |mode: QueueMode| match mode {
            QueueMode::Queue => silk_core::Mode::Queue,
            QueueMode::Steer => silk_core::Mode::Steer,
            QueueMode::Interrupt => silk_core::Mode::Interrupt,
        };
        let request = match &params.action {
            RunAction::Send { text } | RunAction::Queue { text } => {
                RunRequest::Post { text: text.clone(), mode: silk_core::Mode::Queue }
            }
            RunAction::Steer { text } => {
                RunRequest::Post { text: text.clone(), mode: silk_core::Mode::Steer }
            }
            RunAction::Interrupt { text } => {
                RunRequest::Post { text: text.clone(), mode: silk_core::Mode::Interrupt }
            }
            RunAction::SoftStop => RunRequest::Stop { force: false },
            RunAction::ForceStop => RunRequest::Stop { force: true },
            RunAction::Clear => RunRequest::Clear,
            RunAction::Continue => RunRequest::Continue,
            RunAction::SetMode { item: id, mode: m } => {
                RunRequest::SetMode { item: item(id)?, mode: mode(*m) }
            }
            RunAction::Remove { item: id } => RunRequest::Remove { item: item(id)? },
            RunAction::Worker { worker, op } => match op {
                ui::WorkerOp::Steer { text } => {
                    RunRequest::Worker { worker: worker.clone(), text: Some(text.clone()), force: false }
                }
                ui::WorkerOp::Stop => RunRequest::Worker { worker: worker.clone(), text: None, force: false },
            },
        };
        match control::control_of(&self.runtime, &params.uid) {
            Some(control) => {
                if !request.apply(&control)? {
                    return Err(RpcError::new(RpcError::REFUSED, "the run did not take that action"));
                }
            }
            None => {
                // Nothing running: a send starts the next run; anything else
                // has nothing to act on.
                if let RunRequest::Post { text, mode } = request {
                    let submit_mode = match mode {
                        silk_core::Mode::Queue => SubmitMode::Send,
                        silk_core::Mode::Steer => SubmitMode::Steer,
                        silk_core::Mode::Interrupt => SubmitMode::Interrupt,
                    };
                    self.prompt_submit(PromptSubmit {
                        uid: params.uid.clone(),
                        text,
                        mode: submit_mode,
                        attachments: Vec::new(),
                    })?;
                }
            }
        }
        Ok(Ack {})
    }

    // ── grants ───────────────────────────────────────────────────────────

    /// `silk.grant.list`: standing grants, then pins.
    pub fn grant_list(&self, params: GrantListParams) -> Result<GrantList, RpcError> {
        let mut grants: Vec<GrantRow> = self
            .runtime
            .grants
            .all_grants()
            .iter()
            .map(|grant| GrantRow {
                id: control::grant_id(grant),
                kind: GrantKind::Grant,
                subject: if grant.project.is_empty() { "(no project)".into() } else { grant.project.clone() },
                scope: grant.tool_name.clone(),
                group: None,
                uid: None,
                granted_by: Some(grant.granted_by.clone()).filter(|by| !by.is_empty()),
                expires: None,
                floor: None,
                enabled: true,
            })
            .collect();
        grants.extend(self.runtime.pins().all().iter().map(|pin| GrantRow {
            id: format!("pin:{}", pin.name),
            kind: GrantKind::Pin,
            subject: pin.name.clone(),
            scope: pin.path.clone(),
            group: None,
            uid: None,
            granted_by: Some(pin.pinned_by.clone()).filter(|by| !by.is_empty()),
            expires: None,
            floor: None,
            enabled: true,
        }));
        if let Some(uid) = &params.uid {
            grants.retain(|row| row.uid.as_ref().is_none_or(|row_uid| row_uid == uid));
        }
        Ok(GrantList { grants })
    }

    /// `silk.grant.set`: `enabled: false` revokes a grant or unpins a build;
    /// a grant is given by answering a decision, never created here.
    pub fn grant_set(&self, params: GrantSet) -> Result<Ack, RpcError> {
        let exists =
            self.grant_list(GrantListParams::default())?.grants.iter().any(|row| row.id == params.id);
        if params.enabled {
            return if exists {
                Ok(Ack {})
            } else {
                Err(RpcError::new(
                    RpcError::REFUSED,
                    format!("{:?} is not a grant; grants are given by answering a decision", params.id),
                ))
            };
        }
        if !exists {
            return Err(RpcError::new(RpcError::NOT_FOUND, format!("no grant {:?}", params.id)));
        }
        let revoked = match params.id.strip_prefix("pin:") {
            Some(name) => {
                self.runtime.pins().unpin(name).map_err(|reason| RpcError::new(RpcError::REFUSED, reason))?
            }
            None => control::revoke_grant(&self.runtime, &params.id)?,
        };
        if revoked {
            Ok(Ack {})
        } else {
            Err(RpcError::new(RpcError::NOT_FOUND, format!("no grant {:?}", params.id)))
        }
    }
}

/// The open decisions as the contract's rows; only *uid*'s when given.
pub fn decisions_of(runtime: &SilkRuntime, blobs: &BlobStore, uid: Option<&str>) -> Vec<ui::DecisionRequest> {
    runtime
        .decisions
        .list()
        .into_iter()
        .map(|request| {
            let (owner, agent) = control::decision_owner(runtime, &request);
            ui::DecisionRequest {
                id: request.id.clone(),
                uid: owner,
                agent,
                tool: request.tool.clone(),
                args: Content::for_text(&request.args_preview, "text/plain", |bytes| blobs.put(bytes)),
                reason: request.reason.clone(),
                chain: request.chain.clone(),
                preview: None,
            }
        })
        .filter(|row| uid.is_none_or(|uid| row.uid == uid))
        .collect()
}

/// Entries before *before* (all when `None`), at most *limit* (≤ 50) and
/// within the 256 KiB page bound, newest last.
pub fn page(
    session: String,
    entries: Vec<Entry>,
    before: Option<&str>,
    limit: Option<u32>,
) -> Result<HistoryPage, RpcError> {
    let end = match before {
        Some(cursor) => entries
            .iter()
            .position(|entry| entry.id == cursor)
            .ok_or_else(|| RpcError::new(RpcError::NOT_FOUND, format!("no entry {cursor:?} in {session}")))?,
        None => entries.len(),
    };
    let limit = limit.map_or(ui::MAX_PAGE_ENTRIES, |n| (n as usize).clamp(1, ui::MAX_PAGE_ENTRIES));
    let mut start = end.saturating_sub(limit);
    let mut page =
        HistoryPage { session: session.clone(), entries: entries[start..end].to_vec(), before: None };
    while page.check().is_err() && page.entries.len() > 1 {
        page.entries.remove(0);
        start += 1;
    }
    if page.check().is_err() {
        let id = page.entries.first().map(|e| e.id.as_str()).unwrap_or_default();
        return Err(RpcError::new(
            RpcError::LIMIT,
            format!("entry {id:?} exceeds the {} byte page limit", ui::MAX_PAGE_BYTES),
        ));
    }
    page.before = (start > 0).then(|| page.entries.first().map(|e| e.id.clone())).flatten();
    Ok(page)
}

/// The agent-ui view of an agent's live effects (plan §9.3).
pub struct AgentUiView {
    inner: Arc<dyn LiveTarget>,
    uid: String,
    runtime: Arc<SilkRuntime>,
    blobs: Arc<BlobStore>,
}

impl AgentUiView {
    /// A view of node *uid*'s run over *inner*.
    pub fn new(
        inner: Arc<dyn LiveTarget>,
        uid: &str,
        runtime: Arc<SilkRuntime>,
        blobs: Arc<BlobStore>,
    ) -> Self {
        AgentUiView { inner, uid: uid.to_string(), runtime, blobs }
    }

    /// A tool event on `events` as a transcript entry.
    pub fn entry_of(event: &J, blobs: &BlobStore) -> Option<Entry> {
        let kind = event.get("type").and_then(J::as_str)?;
        let body = event.get("body").cloned().unwrap_or(J::Null);
        let text = |key: &str| body.get(key).and_then(J::as_str).unwrap_or_default().to_string();
        let id = format!("ev{}", event.get("seq").map(J::to_string).unwrap_or_default());
        let at = event.get("ts").map(|ts| match ts {
            J::String(text) => text.clone(),
            other => other.to_string(),
        });
        let store = |bytes: &[u8]| blobs.put(bytes);
        match kind {
            "tool.call" => {
                let args = body.get("tool_args").cloned().unwrap_or_else(|| json!({}));
                Some(Entry {
                    id,
                    role: Role::Assistant,
                    at,
                    body: EntryBody::ToolCall {
                        call: text("call_id"),
                        tool: text("tool_name"),
                        args: Content::for_text(&args.to_string(), "application/json", store),
                    },
                })
            }
            "tool.result" => {
                let is_error = body.get("error").and_then(J::as_bool).unwrap_or(false);
                let result = match body.get("result") {
                    Some(J::String(text)) => text.clone(),
                    Some(J::Null) | None => text("error_message"),
                    Some(other) => other.to_string(),
                };
                Some(Entry {
                    id,
                    role: Role::Tool,
                    at,
                    body: EntryBody::ToolResult {
                        call: text("call_id"),
                        tool: text("tool_name"),
                        is_error,
                        content: Content::for_text(&result, "text/plain", store),
                    },
                })
            }
            _ => None,
        }
    }

    fn decisions_event(&self) -> J {
        let event = DecisionsEvent {
            uid: self.uid.clone(),
            pending: decisions_of(&self.runtime, &self.blobs, Some(&self.uid)),
        };
        serde_json::to_value(&event).unwrap_or(J::Null)
    }
}

impl LiveTarget for AgentUiView {
    fn display(&self, name: &str, value: J) -> bool {
        let mirror = (name == CHAT).then(|| value.clone()).filter(J::is_string);
        let sent = self.inner.display(name, value);
        if let Some(text) = mirror {
            self.inner.stream(ui::TRANSCRIPT_PORT, text);
        }
        if name == silk_nodes::kinds::agent::DECISION_CONTROL {
            self.inner.display(ui::DECISIONS_DISPLAY, self.decisions_event());
        }
        sent
    }

    fn stream(&self, port: &str, value: J) -> bool {
        let entry = (port == silk_nodes::kinds::agent::EVENTS_PORT)
            .then(|| Self::entry_of(&value, &self.blobs))
            .flatten();
        let sent = self.inner.stream(port, value);
        if let Some(entry) = entry {
            let event = TranscriptEvent::Entry { entry };
            self.inner.stream(ui::TRANSCRIPT_PORT, serde_json::to_value(&event).unwrap_or(J::Null));
        }
        sent
    }

    fn progress(&self, percent: f64, message: Option<&str>) -> bool {
        self.inner.progress(percent, message)
    }

    fn pulse(&self, port: &str, value: J) -> bool {
        self.inner.pulse(port, value)
    }

    fn finish(&self, outcome: silk_nodes::DetachedOutcome) -> bool {
        // The run is over: whatever it asked is answered or moot.
        self.inner.display(ui::DECISIONS_DISPLAY, self.decisions_event());
        self.inner.finish(outcome)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(id: &str, text: &str) -> Entry {
        Entry {
            id: id.into(),
            role: Role::User,
            at: None,
            body: EntryBody::Message { content: Content::inline(text), citations: Vec::new() },
        }
    }

    #[test]
    fn pages_walk_back_fifty_at_a_time() {
        let entries: Vec<Entry> = (0..120).map(|i| entry(&format!("e{i}"), "x")).collect();
        let first = page("s".into(), entries.clone(), None, None).unwrap();
        assert_eq!(first.entries.len(), 50);
        assert_eq!(first.entries.last().unwrap().id, "e119");
        assert_eq!(first.before.as_deref(), Some("e70"));
        let second = page("s".into(), entries.clone(), first.before.as_deref(), Some(500)).unwrap();
        assert_eq!(second.entries.first().unwrap().id, "e20");
        let third = page("s".into(), entries, second.before.as_deref(), None).unwrap();
        assert_eq!(third.entries.len(), 20);
        assert!(third.before.is_none(), "the oldest page says so");
    }

    #[test]
    fn a_page_stays_under_its_byte_bound() {
        // 50 entries of ~4 KiB each are ~200 KiB; 80 would be over 256 KiB.
        let entries: Vec<Entry> = (0..80).map(|i| entry(&format!("e{i}"), &"y".repeat(4000))).collect();
        let page = page("s".into(), entries, None, None).unwrap();
        assert!(page.check().is_ok());
        assert!(page.entries.len() <= 50);
    }

    #[test]
    fn a_single_oversized_entry_returns_limit_instead_of_dropping_before() {
        let big = "y".repeat(ui::MAX_PAGE_BYTES + 1024);
        let oversized = Entry {
            id: "big".into(),
            role: Role::Assistant,
            at: None,
            body: EntryBody::Message {
                content: Content::Inline { text: big, mime: None },
                citations: Vec::new(),
            },
        };
        let err = page("s".into(), vec![entry("e0", "ok"), oversized], None, None).unwrap_err();
        assert_eq!(err.code, RpcError::LIMIT);
        assert!(err.message.contains("big"), "{err}");
    }

    #[test]
    fn tool_events_become_entries_and_large_results_are_offloaded() {
        let blobs = BlobStore::new();
        let call = json!({"type": "tool.call", "seq": 3, "ts": 1.5,
            "body": {"tool_name": "read_file", "tool_args": {"path": "a"}, "call_id": "c1"}});
        let entry = AgentUiView::entry_of(&call, &blobs).unwrap();
        assert!(matches!(entry.body, EntryBody::ToolCall { ref tool, .. } if tool == "read_file"));
        let big = "z".repeat(10_000);
        let result = json!({"type": "tool.result", "seq": 4,
            "body": {"tool_name": "read_file", "result": big, "call_id": "c1", "error": false}});
        let entry = AgentUiView::entry_of(&result, &blobs).unwrap();
        match entry.body {
            EntryBody::ToolResult { content: Content::Blob(blob), .. } => {
                assert_eq!(blob.size, 10_000);
                assert_eq!(blob.preview.len(), ui::PREVIEW_BYTES);
                assert!(blobs.get(blob.blob.as_str()).is_some());
            }
            other => panic!("expected an offloaded result, got {other:?}"),
        }
        assert!(AgentUiView::entry_of(&json!({"type": "model.request"}), &blobs).is_none());
    }

    #[test]
    fn home_cache_evicts_oldest_entries_past_limit() {
        let mut homes = HomeCache::new(2);
        homes.insert("h1".into(), "/a".into());
        homes.insert("h2".into(), "/b".into());
        assert_eq!(homes.len(), 2);
        homes.insert("h1".into(), "/a2".into());
        assert_eq!(homes.get("h1"), Some("/a2"));
        assert_eq!(homes.len(), 2);
        homes.insert("h3".into(), "/c".into());
        assert_eq!(homes.len(), 2);
        assert_eq!(homes.get("h1"), None, "oldest key evicted");
        assert_eq!(homes.get("h2"), Some("/b"));
        assert_eq!(homes.get("h3"), Some("/c"));
    }
}
