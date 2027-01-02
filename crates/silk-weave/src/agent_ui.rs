// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The `weave-agent-ui/1` methods under `silk.*` (OKFGRAPH plan §9.3), and the
//! live view that feeds the agent surfaces while a run streams.
//!
//! | method | Silk source |
//! |---|---|
//! | `silk.history.page` | the node's transcript ledger (`ledger_root` + `ledger_conv_id` in its state), else its in-memory history |
//! | `silk.blob.get` | the plugin's blob store, then the ledger blob a page named (≤ 256 KiB per call) |
//! | `silk.blob.put` | a file the composer sends in pieces, kept for the next prompt |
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
//! streamed chat text is mirrored onto the `transcript` port and each tool call
//! and result becomes a transcript entry. The service watches the decision
//! registry's change signal so an open approval or question republishes the
//! node's pending list on the `decisions` display.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use serde_json::{json, Value as J};
use silk_core::decision::QuestionAnswer;
use silk_core::pictures;
use silk_ledger::{LedgerKind, PreviewCache};
use silk_nodes::kinds::talk::{self as talk, AgentOption as TalkOption, SharedTalk, Talk, TalkEdit};
use silk_nodes::{ActionOutcome, DetachedLive, SilkCx, SilkKernel};
use silk_runtime::InboxItem;
use silk_runtime::SilkRuntime;
use silk_wire::NodeUid;
use weave_contracts::agent_ui::{
    self as ui, Abilities, Ack, AgentChoice, AgentOption, AgentOptions, AgentOptionsParams, BlobChunk,
    BlobGet, BlobHash, BlobPut, BlobRef, BlobStored, Branch as UiBranch, Content, ContextUse, DecisionAnswer,
    DecisionAnswerParams, DecisionList, DecisionListParams, DecisionQuestion, DecisionResolve,
    DecisionsEvent, Entry, EntryBody, GrantKind, GrantList, GrantListParams, GrantRow, GrantSet, HistoryPage,
    HistoryPageParams, Method, PromptCancel, PromptSubmit, QueueItem, QueueMode, Role, RunAction,
    RunActionParams, RunList, RunListParams, RunRow, RunState, SessionEdit, SessionEdited, SessionOp,
    SessionTree, SessionTreeParams, SubmitMode, Submitted, TranscriptEvent, Verdict, WorkerItem, WorkerState,
};

use crate::blobs::BlobStore;
use crate::channel::ControlChannel;
use crate::control::{self, RunRequest};
use crate::live::{LiveTarget, RecordingLive, CHAT};
use crate::nodes::{state_text, KernelSlot, Nodes, SilkNode};
use crate::out::Out;
use crate::rpc::{parse, reply, wait, wait_for, RpcError};

/// Maximum hash → ledger-path entries retained by [`AgentUi::homes`].
const HOMES_LIMIT: usize = 1024;

/// Files on their way in at one time; the oldest unfinished one goes first.
const UPLOADS_LIMIT: usize = 16;

/// Nodes whose first message can wait at one time; the oldest goes first.
const FIRST_PROMPTS_LIMIT: usize = 32;

/// How long a message waits for a run that is being saved.
const SETTLE: Duration = Duration::from_secs(5);

/// A file the composer is still sending.
#[derive(Debug)]
struct Upload {
    id: String,
    mime: String,
    size: u64,
    bytes: Vec<u8>,
}

/// The contract's row for a picture a turn refers to.
fn picture_row(picture: &pictures::Picture) -> Option<ui::Picture> {
    Some(ui::Picture {
        name: picture.name.clone(),
        mime: picture.mime.clone(),
        size: picture.size,
        width: picture.width,
        height: picture.height,
        blob: BlobHash::parse(&picture.blob).ok()?,
    })
}

/// A turn's words without its picture references, and the pictures as rows.
fn shown(role: Role, text: &str) -> (String, Vec<ui::Picture>) {
    let (text, found) = if role == Role::User { pictures::take(text) } else { pictures::named(text) };
    (text, found.iter().filter_map(picture_row).collect())
}

fn lock_talk(talk: &SharedTalk) -> MutexGuard<'_, Talk> {
    talk.lock().unwrap_or_else(|error| error.into_inner())
}

fn option_row(option: TalkOption, value: String) -> AgentOption {
    AgentOption {
        id: option.id,
        label: option.label,
        value,
        choices: option
            .choices
            .into_iter()
            .map(|choice| AgentChoice { value: choice.value, label: choice.label, note: choice.note })
            .collect(),
    }
}

fn option_rows(talk: &Talk) -> Vec<AgentOption> {
    talk.options
        .iter()
        .cloned()
        .map(|option| {
            let value = talk
                .picks
                .get(&option.id)
                .filter(|value| !value.is_empty())
                .cloned()
                .unwrap_or_else(|| option.value.clone());
            option_row(option, value)
        })
        .collect()
}

fn tree_of(talk: &Talk) -> SessionTree {
    SessionTree {
        current: talk.current().id.clone(),
        branches: talk
            .branches()
            .iter()
            .map(|branch| UiBranch {
                id: branch.id.clone(),
                label: talk.label_of(&branch.id),
                parent: branch.parent.clone(),
                shared: talk.shared_with_current(&branch.id).map(str::to_string),
                at: branch.at.clone(),
            })
            .collect(),
    }
}

fn talk_edit(edit: &SessionOp) -> TalkEdit {
    match edit {
        SessionOp::Fork { entry } => TalkEdit::Fork { entry: entry.clone() },
        SessionOp::Rewind { entry } => TalkEdit::Rewind { entry: entry.clone() },
        SessionOp::Switch { session } => TalkEdit::Switch { branch: session.clone() },
        SessionOp::Remove { session } => TalkEdit::Remove { branch: session.clone() },
    }
}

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
    /// Where a picture a page named is kept: hash → file (bounded FIFO).
    picture_files: Mutex<HomeCache>,
    /// The first message to a node that has not called this plugin yet, by its
    /// uid: the node takes it when the host runs it.
    first_prompts: Mutex<VecDeque<(String, J)>>,
    /// Option picks for a node that has not called this plugin yet:
    /// `(uid, option, value)`, bounded like `first_prompts`.
    first_options: Mutex<VecDeque<(String, String, String)>>,
    /// Files the composer has not finished sending.
    uploads: Mutex<VecDeque<Upload>>,
    /// The pending list last shown for each node, so the decisions display and
    /// waiting progress are only sent when something changed.
    decision_pending: Mutex<BTreeMap<String, Vec<ui::DecisionRequest>>>,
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
            picture_files: Mutex::new(HomeCache::new(HOMES_LIMIT)),
            first_prompts: Mutex::default(),
            first_options: Mutex::default(),
            uploads: Mutex::default(),
            decision_pending: Mutex::default(),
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
            Method::BlobPut => parse(&name, params).and_then(|p| self.blob_put(p)).and_then(|r| reply(&r)),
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
            Method::DecisionAnswer => {
                parse(&name, params).and_then(|p| self.decision_answer(p)).and_then(|r| reply(&r))
            }
            Method::RunList => parse(&name, params).and_then(|p| self.run_list(p)).and_then(|r| reply(&r)),
            Method::RunAction => {
                parse(&name, params).and_then(|p| self.run_action(p)).and_then(|r| reply(&r))
            }
            Method::GrantList => {
                parse(&name, params).and_then(|p| self.grant_list(p)).and_then(|r| reply(&r))
            }
            Method::GrantSet => parse(&name, params).and_then(|p| self.grant_set(p)).and_then(|r| reply(&r)),
            Method::AgentOptions => {
                parse(&name, params).and_then(|p| self.agent_options(p)).and_then(|r| reply(&r))
            }
            Method::SessionTree => {
                parse(&name, params).and_then(|p| self.session_tree(p)).and_then(|r| reply(&r))
            }
            Method::SessionEdit => {
                parse(&name, params).and_then(|p| self.session_edit(p)).and_then(|r| reply(&r))
            }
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
        match self.read_talk(&node)? {
            Some(talk) => self.talk_history_page(talk, &params),
            None => self.state_history_page(&node.state(), &params),
        }
    }

    fn talk_history_page(
        &self,
        talk: &SharedTalk,
        params: &HistoryPageParams,
    ) -> Result<HistoryPage, RpcError> {
        let branch = {
            let held = lock_talk(talk);
            match params.session.as_deref() {
                None => Some(held.current().clone()),
                Some(id) => held
                    .branch(id)
                    .or_else(|| {
                        held.branches()
                            .iter()
                            .find(|branch| branch.extra.get("ledger_conv_id").and_then(J::as_str) == Some(id))
                    })
                    .cloned(),
            }
        }
        .ok_or_else(|| RpcError::new(RpcError::NOT_FOUND, format!("no conversation {:?}", params.session)))?;
        let root = branch
            .extra
            .get("ledger_root")
            .and_then(J::as_str)
            .filter(|root| !root.is_empty())
            .map(str::to_string);
        let conv = branch
            .extra
            .get("ledger_conv_id")
            .and_then(J::as_str)
            .filter(|conv| !conv.is_empty())
            .map(str::to_string);
        let entries = match (root, conv) {
            (Some(root), Some(conv)) => {
                let path = LedgerKind::Transcript.path_in(&root).display().to_string();
                self.ledger_entries(&path, &conv)?
            }
            _ => {
                let mut entries = Vec::new();
                for (index, message) in branch.turns.iter().enumerate() {
                    let id =
                        talk::turn_id(message).map(str::to_string).unwrap_or_else(|| format!("h{index}"));
                    let at = message.get("at").and_then(J::as_str).map(str::to_string);
                    entries.extend(self.message_entries(&id, at, message, None));
                }
                entries
            }
        };
        page(branch.id, entries, params.before.as_deref(), params.limit)
    }

    /// The pre-Talk shape, kept for an agent kind that has not moved its
    /// conversation into the shared store yet.
    fn state_history_page(&self, state: &J, params: &HistoryPageParams) -> Result<HistoryPage, RpcError> {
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
                    let id = talk::turn_id(message).map(str::to_string).unwrap_or_else(|| format!("h{i}"));
                    let at = message.get("at").and_then(J::as_str).map(str::to_string);
                    entries.extend(self.message_entries(&id, at, message, None));
                }
                let session = state.get("conv_id").and_then(J::as_str).unwrap_or("memory").to_string();
                (session, entries)
            }
        };
        page(session, entries, params.before.as_deref(), params.limit)
    }

    /// `silk.session.tree`: every conversation, oldest first.
    pub fn session_tree(&self, params: SessionTreeParams) -> Result<SessionTree, RpcError> {
        let node = self.node(&params.uid)?;
        let talk = self
            .read_talk(&node)?
            .ok_or_else(|| RpcError::new(RpcError::REFUSED, "this node has no conversations to show"))?;
        let tree = tree_of(&lock_talk(talk));
        Ok(tree)
    }

    /// The node's conversations to read, with a saved one brought back from its
    /// ledger first. While a run works they are read as they are.
    fn read_talk<'a>(&self, node: &'a SilkNode) -> Result<Option<&'a SharedTalk>, RpcError> {
        if let Some(mut slot) = node.try_prepare(None) {
            if self.idle(node) {
                self.restore_node_talk(node, &mut slot)?;
            }
        }
        Ok(node.talk())
    }

    fn idle(&self, node: &SilkNode) -> bool {
        let saving = node.live().token.is_some();
        let running = !self.runtime.runs.by_node(&NodeUid::from(node.uid.as_str())).is_empty();
        !saving && !running
    }

    /// Restore a saved ledger conversation while the caller holds its kernel
    /// slot. The caller checks idleness; a live history page must not mutate the
    /// talk a run is stamping.
    fn restore_node_talk(&self, node: &SilkNode, slot: &mut KernelSlot) -> Result<(), RpcError> {
        let mut sink = RecordingLive::default();
        let mut cx = SilkCx::new(&self.runtime, &node.uid, &mut sink);
        slot.kernel.restore_talk(&mut cx).map_err(|error| RpcError::new(RpcError::REFUSED, error.message))
    }

    fn ensure_idle(&self, node: &SilkNode) -> Result<(), RpcError> {
        if !self.idle(node) {
            return Err(RpcError::new(RpcError::REFUSED, "wait until the agent is done, or stop it first"));
        }
        Ok(())
    }

    /// `silk.session.edit`: fork, rewind, switch or remove a conversation.
    pub fn session_edit(&self, params: SessionEdit) -> Result<SessionEdited, RpcError> {
        let node = self.node(&params.uid)?;
        let mut slot = node.try_prepare(None).ok_or_else(|| {
            RpcError::new(RpcError::REFUSED, "wait until the agent is done, or stop it first")
        })?;
        // The compute path holds this same kernel slot until it has published
        // its live token, so the idle check belongs after acquiring the slot.
        self.ensure_idle(&node)?;
        self.restore_node_talk(&node, &mut slot)?;
        let talk = slot
            .kernel
            .talk()
            .ok_or_else(|| RpcError::new(RpcError::REFUSED, "this node has no conversations to edit"))?;
        let edit = talk_edit(&params.edit);
        {
            let held = lock_talk(&talk);
            let missing = match &edit {
                TalkEdit::Fork { entry } | TalkEdit::Rewind { entry } => {
                    let id = talk::entry_turn(entry);
                    (!held.current().turns.iter().any(|turn| talk::turn_id(turn) == Some(id)))
                        .then_some(entry)
                }
                TalkEdit::Switch { branch } | TalkEdit::Remove { branch } => {
                    held.branch(branch).is_none().then_some(branch)
                }
            };
            if let Some(missing) = missing {
                return Err(RpcError::new(RpcError::NOT_FOUND, format!("no conversation entry {missing:?}")));
            }
        }
        let draft = {
            let mut sink = RecordingLive::default();
            let mut cx = SilkCx::new(&self.runtime, &node.uid, &mut sink);
            slot.kernel
                .edit_talk(&edit, &mut cx)
                .map_err(|error| RpcError::new(RpcError::REFUSED, error.message))?
        };
        let tree = tree_of(&lock_talk(&talk));
        self.send_state(&node, &mut slot);
        Ok(SessionEdited { tree, draft })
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
            // A picture that is no longer in memory is read from its file.
            for picture in listed(&message) {
                let file = pictures::file_of(std::path::Path::new(path), &picture);
                self.picture_files
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(picture.blob, file.display().to_string());
            }
            let id = message
                .get("id")
                .and_then(J::as_str)
                .filter(|id| !id.is_empty())
                .unwrap_or(&row.id)
                .to_string();
            let at =
                message.get("at").and_then(J::as_str).map(str::to_string).or_else(|| Some(row.at.clone()));
            entries.extend(self.message_entries(&id, at, &message, blob));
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
        // A saved turn lists its pictures; one in memory has them in its text.
        let mut rows: Vec<ui::Picture> = listed(message).iter().filter_map(picture_row).collect();
        let content = match (blob, message.get("content")) {
            // A body the preview holds whole is shown like any short text.
            (Some(Content::Blob(blob)), _) if blob.preview.len() as u64 == blob.size => {
                Content::Inline { text: shown(role, &blob.preview).0, mime: Some(blob.mime) }
            }
            (Some(Content::Blob(blob)), _) => {
                Content::Blob(BlobRef { preview: shown(role, &blob.preview).0, ..blob })
            }
            (Some(content), _) => content,
            (None, Some(J::String(text))) => {
                let (text, found) = shown(role, text);
                if rows.is_empty() {
                    rows = found;
                }
                Content::for_text(&text, "text/plain", self.store())
            }
            (None, Some(J::Null) | None) => Content::inline(""),
            (None, Some(other)) => Content::for_text(&other.to_string(), "application/json", self.store()),
        };
        let mut out = Vec::new();
        if role == Role::Tool {
            out.push(Entry {
                id: id.to_string(),
                role,
                at,
                body: EntryBody::ToolResult {
                    call: message.get("tool_call_id").and_then(J::as_str).unwrap_or_default().to_string(),
                    tool: message.get("name").and_then(J::as_str).unwrap_or_default().to_string(),
                    // A saved turn keeps the answer and not whether it failed.
                    is_error: silk_core::reflection::parse_tool_error(content.shown()).0,
                    content,
                },
                pictures: rows,
            });
            return out;
        }
        let calls = message.get("tool_calls").and_then(J::as_array).cloned().unwrap_or_default();
        if !content.shown().is_empty() || !rows.is_empty() || calls.is_empty() {
            out.push(Entry {
                id: id.to_string(),
                role,
                at: at.clone(),
                body: EntryBody::Message { content, citations: Vec::new() },
                pictures: rows,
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
                pictures: Vec::new(),
            });
        }
        out
    }

    /// A picture's bytes: from memory, or from the file a page named.
    fn picture(&self, hash: &str) -> Option<Arc<Vec<u8>>> {
        let file = self.picture_files.lock().unwrap_or_else(|e| e.into_inner()).get(hash).map(str::to_string);
        file.map_or_else(|| pictures::bytes(hash), |file| pictures::load(std::path::Path::new(&file), hash))
    }

    /// `silk.blob.get`: one range of at most 256 KiB.
    pub fn blob_get(&self, params: BlobGet) -> Result<BlobChunk, RpcError> {
        params.check().map_err(|e| RpcError::new(RpcError::LIMIT, e.to_string()))?;
        let hash = params.hash.as_str().to_string();
        if let Some(bytes) = self.blobs.get(&hash).or_else(|| self.picture(&hash)) {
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

    /// `silk.blob.put`: one piece of a file the next prompt will name.
    ///
    /// Pieces come in order; the last one is answered with the file's hash.
    /// What the file is, is read from its bytes: the caller's word for it only
    /// has to agree.
    pub fn blob_put(&self, params: BlobPut) -> Result<BlobStored, RpcError> {
        let piece = params.bytes().map_err(|e| RpcError::new(RpcError::LIMIT, e.to_string()))?;
        let mut uploads = self.uploads.lock().unwrap_or_else(|e| e.into_inner());
        if params.offset == 0 {
            uploads.retain(|upload| upload.id != params.upload);
            while uploads.len() >= UPLOADS_LIMIT {
                uploads.pop_front();
            }
            uploads.push_back(Upload {
                id: params.upload.clone(),
                mime: params.mime.clone(),
                size: params.size,
                bytes: Vec::new(),
            });
        }
        let Some(at) = uploads.iter().position(|upload| upload.id == params.upload) else {
            return Err(RpcError::new(RpcError::LIMIT, "the first piece of this file is missing"));
        };
        let upload = &mut uploads[at];
        if upload.bytes.len() as u64 != params.offset || upload.size != params.size {
            uploads.remove(at);
            return Err(RpcError::new(RpcError::LIMIT, "the pieces of this file are out of order"));
        }
        upload.bytes.extend_from_slice(&piece);
        let received = upload.bytes.len() as u64;
        if received < upload.size {
            return Ok(BlobStored { received, blob: None });
        }
        let Some(upload) = uploads.remove(at) else {
            return Err(RpcError::internal("the file was lost"));
        };
        drop(uploads);
        let refused = |why: String| RpcError::new(RpcError::REFUSED, why);
        let blob = if upload.mime.starts_with("image/") {
            let picture = pictures::put("picture", &upload.bytes).map_err(refused)?;
            if picture.mime != upload.mime {
                return Err(refused(format!("this file is {}, not {}", picture.mime, upload.mime)));
            }
            BlobHash::parse(&picture.blob).map_err(|e| RpcError::internal(e.to_string()))?
        } else if upload.mime.starts_with("text/") && std::str::from_utf8(&upload.bytes).is_ok() {
            self.blobs.put(&upload.bytes)
        } else {
            return Err(refused(format!("an agent takes pictures and text files, not {}", upload.mime)));
        };
        Ok(BlobStored { received, blob: Some(blob) })
    }

    /// What an attachment adds to the prompt: a picture's reference, or the
    /// file's name and its text.
    fn attached(&self, attachment: &ui::Attachment) -> Result<String, RpcError> {
        let Content::Blob(blob) = &attachment.content else {
            return Ok(format!("[{}]\n{}", attachment.name, attachment.content.shown()));
        };
        let hash = blob.blob.as_str();
        if let Some(bytes) = pictures::bytes(hash) {
            let picture = pictures::put(&attachment.name, &bytes)
                .map_err(|why| RpcError::new(RpcError::REFUSED, why))?;
            return Ok(picture.reference());
        }
        let Some(bytes) = self.blobs.get(hash) else {
            return Err(RpcError::new(
                RpcError::UNKNOWN_BLOB,
                format!("{} is no longer here; attach it again", attachment.name),
            ));
        };
        Ok(format!("[{}]\n{}", attachment.name, String::from_utf8_lossy(&bytes)))
    }

    /// `silk.prompt.submit`: into the live run's queue, or the agent's next run.
    ///
    /// Weave names a node to this plugin only when it runs. A message to one
    /// that has not run yet waits here, and the empty answer asks the window to
    /// start the node, which then runs with this message and not with its own
    /// prompt.
    pub fn prompt_submit(&self, params: PromptSubmit) -> Result<Submitted, RpcError> {
        let mut text = params.text.clone();
        for attachment in &params.attachments {
            if !text.is_empty() {
                text.push_str("\n\n");
            }
            text.push_str(&self.attached(attachment)?);
        }
        if text.trim().is_empty() {
            return Err(RpcError::params("silk.prompt.submit needs text"));
        }
        let mode = match params.mode {
            SubmitMode::Send | SubmitMode::Queue => silk_core::Mode::Queue,
            SubmitMode::Steer => silk_core::Mode::Steer,
            SubmitMode::Interrupt => silk_core::Mode::Interrupt,
        };
        let prompt = json!({"text": text, "mode": mode.as_str()});
        let node = match self.nodes.by_uid(&params.uid) {
            Some(node) => node,
            None => {
                self.hold_first(&params.uid, prompt.clone());
                // The node may have run for the first time just now. Then either
                // it took the message, or the message is still here.
                match self.nodes.by_uid(&params.uid) {
                    Some(node) if self.first_prompt(&params.uid).is_some() => node,
                    _ => return Ok(Submitted::default()),
                }
            }
        };
        let runs = self.runtime.runs.by_node(&NodeUid::from(node.uid.as_str()));
        if let Some(run) = runs.first() {
            if let Some(item) = run.control().post(&text, mode) {
                return Ok(Submitted { run: Some(run.run_id().to_string()), queued: Some(item.to_string()) });
            }
        }
        // A run that gave its last answer is still being saved, and its state
        // would replace this message: wait for that first.
        let patience = Instant::now() + SETTLE;
        while node.live().token.is_some() && Instant::now() < patience {
            std::thread::sleep(Duration::from_millis(10));
        }
        let outcome = self.pulse_run(&node, prompt)?;
        if outcome == ActionOutcome::Reevaluate {
            if let Some(doc_uid) = node.doc_uid() {
                match self.trigger(doc_uid) {
                    Ok(()) => {}
                    // Weave does not let a plugin run nodes. The prompt waits
                    // in the agent; no run and no queue item in the answer
                    // asks the window to start the node.
                    Err(e) if e.code == RpcError::NOT_GRANTED => return Ok(Submitted::default()),
                    Err(e) => return Err(e),
                }
            }
        }
        Ok(Submitted { run: None, queued: Some("next".to_string()) })
    }

    /// Keep *prompt* for node *uid*; a newer one joins it.
    fn hold_first(&self, uid: &str, prompt: J) {
        let mut held = self.first_prompts.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, before)) = held.iter_mut().find(|(of, _)| of == uid) {
            let text = |p: &J| p["text"].as_str().unwrap_or_default().to_string();
            before["text"] = json!(format!("{}\n\n{}", text(before), text(&prompt)));
            return;
        }
        if held.len() >= FIRST_PROMPTS_LIMIT {
            held.pop_front();
        }
        held.push_back((uid.to_string(), prompt));
    }

    /// The message waiting for node *uid*'s first run, as its `run` pulse.
    pub fn first_prompt(&self, uid: &str) -> Option<J> {
        let mut held = self.first_prompts.lock().unwrap_or_else(|e| e.into_inner());
        let at = held.iter().position(|(of, _)| of == uid)?;
        held.remove(at).map(|(_, prompt)| prompt)
    }

    fn hold_first_option(&self, uid: &str, option: &str, value: &str) {
        let mut held = self.first_options.lock().unwrap_or_else(|error| error.into_inner());
        held.retain(|(of, name, _)| of != uid || name != option);
        if held.len() >= FIRST_PROMPTS_LIMIT {
            held.pop_front();
        }
        held.push_back((uid.to_string(), option.to_string(), value.to_string()));
    }

    /// Apply picks held for a node's first run. A kind that does not expose a
    /// Talk yet keeps them queued for the compute that does.
    pub fn apply_first_options(&self, uid: &str, kernel: &mut dyn SilkKernel) {
        let Some(talk) = kernel.talk() else { return };
        let pending = {
            let mut held = self.first_options.lock().unwrap_or_else(|error| error.into_inner());
            let mut pending = Vec::new();
            let mut at = 0;
            while at < held.len() {
                if held[at].0 == uid {
                    if let Some((_, option, value)) = held.remove(at) {
                        pending.push((option, value));
                    }
                } else {
                    at += 1;
                }
            }
            pending
        };
        if pending.is_empty() {
            return;
        }
        let mut held = lock_talk(&talk);
        for (option, value) in pending {
            // An empty value is an explicit return to the session's first value.
            held.picks.insert(option, value);
        }
    }

    /// `silk.agent.options`: the last lists a known node reported, or the ask
    /// an external agent kind can answer before its first run.
    pub fn agent_options(&self, params: AgentOptionsParams) -> Result<AgentOptions, RpcError> {
        let requested = params.settings.get("agent").map(String::as_str);
        if let Some(node) = self.nodes.by_uid(&params.uid) {
            if let Some(talk) = node.talk() {
                let held = lock_talk(talk);
                let known = option_rows(&held);
                let same_agent = match (requested, held.options_agent.as_deref()) {
                    (None, _) => true,
                    (Some(""), agent) => agent == Some("claude-code"),
                    (Some(requested), agent) => agent == Some(requested),
                };
                // options_agent also distinguishes a known empty list from a
                // node that has not asked its agent yet.
                if same_agent && (!known.is_empty() || held.options_agent.is_some() || params.kind.is_none())
                {
                    return Ok(AgentOptions { options: known });
                }
            }
        }
        if requested.is_some_and(|agent| agent == "custom") {
            return Err(RpcError::new(RpcError::REFUSED, "a custom agent cannot be started by this plugin"));
        }
        match params.kind.as_deref() {
            Some("silk.acp_agent") => {
                let agent = requested.unwrap_or_default().to_string();
                let handle = self.runtime.handle().clone();
                let asked = wait_for(&handle, "the agent's options", Duration::from_secs(65), {
                    let handle = handle.clone();
                    async move {
                        tokio::task::spawn_blocking(move || {
                            silk_nodes::kinds::acp_options::ask(&agent, &handle)
                        })
                        .await
                    }
                })?
                .map_err(|error| RpcError::internal(format!("the option worker stopped: {error}")))?
                .map_err(|error| RpcError::new(RpcError::REFUSED, error))?;
                Ok(AgentOptions {
                    options: asked
                        .into_iter()
                        .map(|option| {
                            let value = option.value.clone();
                            option_row(option, value)
                        })
                        .collect(),
                })
            }
            Some("silk.agent") => Ok(AgentOptions::default()),
            _ => Err(RpcError::new(RpcError::REFUSED, "run this agent once first")),
        }
    }

    /// Hold one option pick, for the next turn or for a node's first run.
    fn set_option(&self, uid: &str, option: &str, value: &str) -> Result<(), RpcError> {
        let Some(node) = self.nodes.by_uid(uid) else {
            self.hold_first_option(uid, option, value);
            return Ok(());
        };
        // A run that just ended left its state to be taken over: first that,
        // then the pick, or the pick would be lost with it.
        drop(node.try_prepare(None));
        let talk =
            node.talk().ok_or_else(|| RpcError::new(RpcError::REFUSED, "this node has no options to set"))?;
        {
            let mut held = lock_talk(talk);
            // Without lists yet, the pick is kept until the agent has said them.
            if !held.options.is_empty() && !held.options.iter().any(|known| known.id == option) {
                return Err(RpcError::new(RpcError::NOT_FOUND, format!("no option {option:?}")));
            }
            // Keep an empty pick: ACP reads it as "the session's first value".
            held.picks.insert(option.to_string(), value.to_string());
        }
        // A run that holds the kernel reports the state when it ends.
        if let Some(mut slot) = node.try_prepare(None) {
            self.send_state(&node, &mut slot);
        }
        Ok(())
    }

    /// Tell the host the kernel's new state without advancing `host_state`.
    /// If the host dropped this frame, its next compute brings the old state;
    /// leaving the watermark old makes that snapshot a no-op rather than an
    /// undo of the edit.
    fn send_state(&self, node: &SilkNode, slot: &mut crate::nodes::KernelSlot) {
        let now = state_text(slot.kernel.as_ref());
        if now != slot.host_state {
            if let (Some(out), Some(text)) = (&self.out, &now) {
                out.send(&json!({"op": "set_state", "instance": node.instance, "state": text}), &[]);
            }
        }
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
        self.send_state(node, &mut slot);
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

    /// `silk.decision.list`. A host that can show typed answers says so with
    /// `typed_answers: true`; that is remembered for this process so a
    /// question asked early does not wait for someone to open the panel.
    pub fn decision_list(&self, params: DecisionListParams) -> Result<DecisionList, RpcError> {
        if params.typed_answers {
            self.runtime.decisions.mark_typed_answers();
        }
        Ok(DecisionList { decisions: self.decisions(params.uid.as_deref()) })
    }

    /// Send each live node its `decisions` display and waiting progress when
    /// its pending list changed. The registry's change signal calls this for
    /// approvals and questions alike, so an open question shows on the node
    /// and clears at once when answered, declined, withdrawn or stopped.
    pub fn sync_decisions(&self) {
        let mut live = BTreeSet::new();
        for node in self.nodes.all() {
            let (coalescer, view) = {
                let slot = node.live();
                (slot.coalescer.clone(), slot.view.clone())
            };
            if coalescer.is_none() && view.is_none() {
                self.decision_pending.lock().unwrap_or_else(|e| e.into_inner()).remove(&node.uid);
                continue;
            }
            live.insert(node.uid.clone());
            let pending = decisions_of(&self.runtime, &self.blobs, Some(&node.uid));
            let changed = {
                let mut last = self.decision_pending.lock().unwrap_or_else(|e| e.into_inner());
                if last.get(&node.uid) == Some(&pending) {
                    false
                } else {
                    last.insert(node.uid.clone(), pending.clone());
                    true
                }
            };
            if changed {
                self.show_decisions(&node.uid, &coalescer, &view, pending);
            }
        }
        self.decision_pending.lock().unwrap_or_else(|e| e.into_inner()).retain(|uid, _| live.contains(uid));
    }

    /// Send node *uid*'s `decisions` display and waiting progress now, even if
    /// its pending list looks unchanged, for an answer that races the watcher.
    pub fn refresh_decisions(&self, uid: &str) {
        let Some(node) = self.nodes.by_uid(uid) else { return };
        let (coalescer, view) = {
            let slot = node.live();
            (slot.coalescer.clone(), slot.view.clone())
        };
        if coalescer.is_none() && view.is_none() {
            return;
        }
        let pending = decisions_of(&self.runtime, &self.blobs, Some(uid));
        self.decision_pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(uid.to_string(), pending.clone());
        self.show_decisions(uid, &coalescer, &view, pending);
    }

    fn show_decisions(
        &self,
        uid: &str,
        coalescer: &Option<Arc<crate::live::CoalescingDetachedLive>>,
        view: &Option<Arc<dyn crate::live::LiveTarget>>,
        pending: Vec<ui::DecisionRequest>,
    ) {
        let event = DecisionsEvent { uid: uid.to_string(), pending: pending.clone() };
        let payload = serde_json::to_value(&event).unwrap_or(J::Null);
        let waiting = !pending.is_empty();
        // Go through the coalescer when live so buffered chat text flushes
        // strictly before this decisions frame.
        if let Some(coalescer) = coalescer {
            coalescer.display(ui::DECISIONS_DISPLAY, payload);
            coalescer.set_waiting(waiting);
        } else if let Some(view) = view {
            view.display(ui::DECISIONS_DISPLAY, payload);
            if waiting {
                view.progress(0.0, Some(silk_nodes::kinds::agent::WAITING_TEXT));
            }
        }
    }

    /// `silk.decision.resolve`, then the owner's `decisions` display again.
    pub fn decision_resolve(&self, params: DecisionResolve) -> Result<Ack, RpcError> {
        if self.runtime.decisions.is_question(&params.id) {
            return Err(RpcError::new(
                RpcError::REFUSED,
                format!("decision {} is a question; answer it with decision.answer", params.id),
            ));
        }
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
        match owner {
            Some(uid) => self.refresh_decisions(&uid),
            None => self.sync_decisions(),
        }
        Ok(Ack {})
    }

    /// `silk.decision.answer`: a question is answered with text or a decline;
    /// an approval is refused. Then the owner's `decisions` display again.
    pub fn decision_answer(&self, params: DecisionAnswerParams) -> Result<Ack, RpcError> {
        let answer = match &params.answer {
            DecisionAnswer::Text { text } => QuestionAnswer::Text { text: text.clone() },
            DecisionAnswer::Declined => QuestionAnswer::Declined,
        };
        let owner = self
            .runtime
            .decisions
            .questions()
            .into_iter()
            .find(|request| request.id == params.id)
            .map(|request| control::question_owner(&self.runtime, &request).0);
        match self.runtime.decisions.answer_question(&params.id, &answer) {
            Ok(()) => {
                match owner {
                    Some(uid) => self.refresh_decisions(&uid),
                    None => self.sync_decisions(),
                }
                Ok(Ack {})
            }
            Err(silk_runtime::QuestionError::NotFound(why)) => Err(RpcError::new(RpcError::NOT_FOUND, why)),
            Err(silk_runtime::QuestionError::NotAQuestion(why)) => Err(RpcError::new(RpcError::REFUSED, why)),
            Err(silk_runtime::QuestionError::OverLimit(why)) => Err(RpcError::new(RpcError::LIMIT, why)),
            Err(silk_runtime::QuestionError::Invalid(why)) => Err(RpcError::params(why)),
        }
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
            return self.with_talk(
                uid,
                RunRow {
                    uid: uid.to_string(),
                    label: label.to_string(),
                    state: RunState::Idle,
                    run: None,
                    queue: Vec::new(),
                    workers: Vec::new(),
                    outcome: None,
                    ..RunRow::default()
                },
            );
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
                text: pictures::named(&item.text).0,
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
        self.with_talk(
            uid,
            RunRow {
                uid: uid.to_string(),
                label,
                state,
                run: Some(snapshot.run_id),
                queue,
                workers,
                outcome: None,
                ..RunRow::default()
            },
        )
    }

    fn with_talk(&self, uid: &str, mut row: RunRow) -> RunRow {
        let node = self.nodes.by_uid(uid);
        if let Some(talk) = node.as_ref().and_then(|node| node.talk()) {
            let held = lock_talk(talk);
            row.context = held.current().usage.map(|usage| ContextUse { used: usage.used, size: usage.size });
            row.model = held.model.clone();
            row.options = option_rows(&held);
            row.abilities = Abilities { fork: true, rewind: true, as_text: !held.cursors };
        }
        row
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
            RunAction::SetOption { option, value } => {
                self.set_option(&params.uid, option, value)?;
                return Ok(Ack {});
            }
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

/// The pictures a saved turn lists beside its text.
fn listed(message: &J) -> Vec<pictures::Picture> {
    message
        .get(silk_nodes::kinds::agent::PICTURES_KEY)
        .and_then(J::as_array)
        .into_iter()
        .flatten()
        .filter_map(J::as_str)
        .flat_map(pictures::find)
        .collect()
}

/// The open approvals and questions as the contract's rows, in the order
/// asked; only *uid*'s when given. A question carries `question` and never
/// approval wording; an old host that never announced typed answers never
/// receives one here because the plugin did not open it.
pub fn decisions_of(runtime: &SilkRuntime, blobs: &BlobStore, uid: Option<&str>) -> Vec<ui::DecisionRequest> {
    runtime
        .decisions
        .inbox()
        .into_iter()
        .map(|item| match item {
            InboxItem::Decision(request) => {
                let (owner, agent) = control::decision_owner(runtime, &request);
                ui::DecisionRequest {
                    id: request.id.clone(),
                    uid: owner,
                    agent,
                    tool: format!("{} · {}", request.tool, request.risk.as_str()),
                    args: Content::for_text(&request.args_preview, "text/plain", |bytes| blobs.put(bytes)),
                    reason: request.reason.clone(),
                    chain: request.chain.clone(),
                    preview: None,
                    question: None,
                }
            }
            InboxItem::Question(request) => {
                let (owner, agent) = control::question_owner(runtime, &request);
                ui::DecisionRequest {
                    id: request.id.clone(),
                    uid: owner,
                    agent,
                    tool: "ask_user".to_string(),
                    args: Content::inline(""),
                    reason: String::new(),
                    chain: request.chain.clone(),
                    preview: None,
                    question: Some(DecisionQuestion {
                        prompt: request.prompt.clone(),
                        reason: request.reason.clone(),
                        choices: request.choices.clone(),
                    }),
                }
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

    /// What `events` says that belongs in a transcript: the person's own words
    /// and the tool calls. The answer itself streams as text.
    pub fn entry_of(event: &J, blobs: &BlobStore) -> Option<Entry> {
        let kind = event.get("type").and_then(J::as_str)?;
        let body = event.get("body").cloned().unwrap_or(J::Null);
        let text = |key: &str| body.get(key).and_then(J::as_str).unwrap_or_default().to_string();
        let id = format!("ev{}", event.get("seq").map(J::to_string).unwrap_or_default());
        // The loop's clock is epoch seconds; the contract's is RFC 3339.
        let at = event.get("ts").and_then(|ts| match ts {
            J::String(text) => Some(text.clone()),
            other => other.as_f64().and_then(silk_ledger::time::iso_at),
        });
        let store = |bytes: &[u8]| blobs.put(bytes);
        match kind {
            // What the person said: the run's prompt, and what they put in
            // while it ran.
            "run.prompt" | "run.steered" => {
                let (said, pictures) = shown(Role::User, &text("text"));
                Some(Entry {
                    id: if kind == "run.prompt" { "prompt".to_string() } else { id },
                    role: Role::User,
                    at,
                    body: EntryBody::Message {
                        content: Content::for_text(&said, "text/plain", store),
                        citations: Vec::new(),
                    },
                    pictures,
                })
            }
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
                    pictures: Vec::new(),
                })
            }
            "tool.result" => {
                let is_error = body.get("error").and_then(J::as_bool).unwrap_or(false);
                let result = match body.get("result") {
                    Some(J::String(text)) => text.clone(),
                    Some(J::Null) | None => text("error_message"),
                    Some(other) => other.to_string(),
                };
                let (result, pictures) = shown(Role::Tool, &result);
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
                    pictures,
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
            pictures: Vec::new(),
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
            pictures: Vec::new(),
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
        assert_eq!(entry.at.as_deref(), Some("1970-01-01T00:00:01.500Z"), "the contract's RFC 3339");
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
    fn what_the_person_said_becomes_their_message() {
        let blobs = BlobStore::new();
        for kind in ["run.prompt", "run.steered"] {
            let event = json!({"type": kind, "seq": 7, "ts": 2.0, "body": {"text": "Look again"}});
            let entry = AgentUiView::entry_of(&event, &blobs).unwrap();
            assert_eq!(entry.role, Role::User);
            assert!(
                matches!(entry.body, EntryBody::Message { ref content, .. } if content.shown() == "Look again")
            );
            assert!(entry.at.is_some());
        }
    }

    #[test]
    fn a_picture_is_a_row_beside_the_words() {
        let blobs = BlobStore::new();
        let picture = pictures::put("cat.png", pictures::ONE_PIXEL).unwrap();
        let said = format!("What is this?\n\n{}", picture.reference());
        let event = json!({"type": "run.prompt", "seq": 1, "body": {"text": said}});
        let entry = AgentUiView::entry_of(&event, &blobs).unwrap();
        assert!(
            matches!(entry.body, EntryBody::Message { ref content, .. } if content.shown() == "What is this?")
        );
        assert_eq!((entry.pictures[0].name.as_str(), entry.pictures[0].width), ("cat.png", 1));
        assert_eq!(entry.pictures[0].blob.as_str(), picture.blob);

        let answer =
            json!({"content": "This file is a picture.", "picture": picture.reference()}).to_string();
        let event =
            json!({"type": "tool.result", "seq": 2, "body": {"tool_name": "view_file", "result": answer}});
        let entry = AgentUiView::entry_of(&event, &blobs).unwrap();
        assert_eq!(entry.pictures.len(), 1);
        match entry.body {
            EntryBody::ToolResult { content, .. } => {
                assert!(content.shown().contains("[cat.png]") && !content.shown().contains("blob:"));
            }
            other => panic!("expected a result, got {other:?}"),
        }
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
