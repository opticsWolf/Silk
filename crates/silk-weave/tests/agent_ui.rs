// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The weave-agent-ui methods round-tripped through `Service::rpc` against a
//! real Silk runtime (OKFGRAPH plan §9.3): an offloaded body's 4 KiB preview
//! and its chunked `blob.get`, decisions, the run queue, and grants.

use std::sync::{Arc, Mutex};

use serde_json::{json, Value as J};
use silk_core::toolbox::Floor;
use silk_core::{Decision, DecisionRequest, QuestionAnswer, QuestionReply, QuestionRequest};
use silk_nodes::DetachedLive;
use silk_runtime::{RunSpec, SilkRuntime};
use silk_weave::nodes::SilkNode;
use silk_weave::{kinds, ControlChannel, Out, RpcError, Service};
use weave_contracts::agent_ui::{
    BlobChunk, BlobGet, Content, EntryBody, HistoryPage, RunList, RunState, MAX_BLOB_CHUNK, PREVIEW_BYTES,
};

struct Fixture {
    service: Service,
    runtime: Arc<SilkRuntime>,
    frames: Arc<Mutex<Vec<u8>>>,
    channel: Arc<ControlChannel>,
    _root: tempfile::TempDir,
}

impl Fixture {
    fn captured_frames(&self) -> Vec<J> {
        let bytes = self.frames.lock().unwrap().clone();
        let mut cursor = std::io::Cursor::new(bytes);
        let mut headers = Vec::new();
        while let Ok(Some((header, _))) = weave_node::wire::read_frame(&mut cursor) {
            headers.push(header);
        }
        headers
    }
}

struct SharedBuf(Arc<Mutex<Vec<u8>>>);

impl std::io::Write for SharedBuf {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        self.service.release_all(std::time::Duration::from_secs(1));
        let _ = self.runtime.shutdown_blocking();
    }
}

fn fixture() -> Fixture {
    let root = tempfile::tempdir().unwrap();
    let runtime = SilkRuntime::builder().root(root.path()).build().unwrap();
    let frames = Arc::new(Mutex::new(Vec::new()));
    let out = Out::new(Box::new(SharedBuf(Arc::clone(&frames))));
    let channel = ControlChannel::new(out.clone());
    let service = Service::new(runtime.clone(), out, Arc::clone(&channel));
    Fixture { service, runtime, frames, channel, _root: root }
}

/// A resident `silk.agent` node "1" holding *state*.
fn agent(fixture: &Fixture, state: &J) -> Arc<SilkNode> {
    let node = fixture.service.nodes().get_or_insert(1, "silk.agent", || {
        Arc::new(SilkNode::new("silk.agent", "1", 1, kinds::make("silk.agent").unwrap()))
    });
    drop(node.prepare(Some(&state.to_string())));
    node
}

/// Give *node* a live frame target, agent-ui view and coalescer, as a
/// detached run has while it is working, and return the coalescer.
fn attach_live(fixture: &Fixture, node: &Arc<SilkNode>) -> Arc<silk_weave::live::CoalescingDetachedLive> {
    use silk_weave::live::{CoalescingDetachedLive, FrameTarget};
    use silk_weave::{AgentUiView, BlobStore};
    let out = Out::new(Box::new(SharedBuf(Arc::clone(&fixture.frames))));
    let target = Arc::new(FrameTarget::new(out.clone(), node.instance));
    out.send(&json!({"op": "detached", "instance": node.instance}), &[]);
    target.open();
    let view: Arc<dyn silk_weave::LiveTarget> = Arc::new(AgentUiView::new(
        target.clone(),
        &node.uid,
        Arc::clone(&fixture.runtime),
        Arc::new(BlobStore::new()),
    ));
    let coalescer = Arc::new(CoalescingDetachedLive::new(Arc::clone(&view)));
    {
        let mut live = node.live();
        live.target = Some(target);
        live.coalescer = Some(Arc::clone(&coalescer));
        live.view = Some(view);
    }
    coalescer
}

fn wait_until(what: &str, mut done: impl FnMut() -> bool) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while !done() {
        assert!(std::time::Instant::now() < deadline, "timed out waiting for {what}");
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

/// The JSON value carried by a display frame.
fn frame_json(frame: &J) -> Option<J> {
    let text = frame.get("value")?.get("json")?.as_str()?;
    serde_json::from_str(text).ok()
}

/// The `decisions` displays sent for *uid*, oldest first.
fn decisions_frames(fixture: &Fixture, uid: &str) -> Vec<J> {
    fixture
        .captured_frames()
        .into_iter()
        .filter(|frame| frame["op"] == "display" && frame["name"] == "decisions")
        .filter_map(|frame| frame_json(&frame))
        .filter(|value| value["uid"] == uid)
        .collect()
}

/// The progress messages sent so far, in order.
fn progress_messages(fixture: &Fixture) -> Vec<String> {
    fixture
        .captured_frames()
        .into_iter()
        .filter(|frame| frame["op"] == "progress")
        .filter_map(|frame| frame["message"].as_str().map(str::to_string))
        .collect()
}

fn run_state(fixture: &Fixture, uid: &str) -> RunState {
    let list: RunList = serde_json::from_value(rpc(fixture, "silk.run.list", json!({"uid": uid}))).unwrap();
    list.runs.first().expect("a run row").state
}

/// A resident `silk.acp_agent` node "acp" holding *state*.
fn acp_agent(fixture: &Fixture, state: &J) -> Arc<SilkNode> {
    let node = fixture.service.nodes().get_or_insert(2, "silk.acp_agent", || {
        Arc::new(SilkNode::new("silk.acp_agent", "acp", 2, kinds::make("silk.acp_agent").unwrap()))
    });
    drop(node.prepare(Some(&state.to_string())));
    node
}

fn rpc(fixture: &Fixture, method: &str, params: J) -> J {
    fixture.service.rpc(method, &params).unwrap_or_else(|e| panic!("{method}: {e:?}"))
}

fn rpc_error(fixture: &Fixture, method: &str, params: J) -> RpcError {
    match fixture.service.rpc(method, &params) {
        Ok(answer) => panic!("{method} answered {answer}"),
        Err(error) => error,
    }
}

/// A saved turn has the tool's answer only; a failure still shows as one.
#[test]
fn a_saved_tool_failure_stays_a_failure() {
    let fixture = fixture();
    let refused = json!({"error": "The call to 'git_push' is not allowed."}).to_string();
    let state = json!({
        "conv_id": "conv-1",
        "history": [
            {"role": "tool", "tool_call_id": "c1", "name": "git_push", "content": refused},
            {"role": "tool", "tool_call_id": "c2", "name": "git_push", "content": "exit code: 0"},
        ],
    });
    agent(&fixture, &state);
    let page: HistoryPage =
        serde_json::from_value(rpc(&fixture, "silk.history.page", json!({"uid": "1"}))).unwrap();
    let failed: Vec<bool> = page
        .entries
        .iter()
        .filter_map(|entry| match &entry.body {
            EntryBody::ToolResult { is_error, .. } => Some(*is_error),
            _ => None,
        })
        .collect();
    assert_eq!(failed, [true, false]);
}

#[test]
fn a_large_body_pages_as_a_preview_and_reassembles_from_chunks() {
    let fixture = fixture();
    // ~600 KiB with two-byte characters, so the preview cut has to respect
    // UTF-8 boundaries and the body needs three 256 KiB chunks.
    let big: String =
        (0..450_000).map(|i| if i % 3 == 0 { 'é' } else { 'x' }).collect::<String>() + "\nthe end";
    assert!(big.len() > 2 * MAX_BLOB_CHUNK as usize);
    let state = json!({
        "conv_id": "conv-1",
        "history": [
            {"role": "user", "content": big},
            {"role": "assistant", "content": "", "tool_calls": [
                {"call_id": "c1", "tool_name": "read_file", "tool_args": {"path": "a.txt"}}
            ]},
            {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": "contents"},
        ],
    });
    agent(&fixture, &state);

    let page: HistoryPage =
        serde_json::from_value(rpc(&fixture, "silk.history.page", json!({"uid": "1"}))).unwrap();
    assert!(page.check().is_ok());
    assert_eq!(page.session, "conv-1");
    assert_eq!(page.entries.len(), 3, "{:?}", page.entries);
    let blob = match &page.entries[0].body {
        EntryBody::Message { content: Content::Blob(blob), .. } => blob.clone(),
        other => panic!("the large body should be offloaded: {other:?}"),
    };
    assert_eq!(blob.size, big.len() as u64);
    assert!(blob.preview.len() <= PREVIEW_BYTES && blob.preview.len() >= PREVIEW_BYTES - 1);
    assert!(big.starts_with(&blob.preview));
    assert!(
        matches!(&page.entries[1].body, EntryBody::ToolCall { tool, call, .. } if tool == "read_file" && call == "c1")
    );
    assert!(matches!(&page.entries[2].body, EntryBody::ToolResult { call, .. } if call == "c1"));

    let mut bytes = Vec::new();
    let mut calls = 0;
    for get in BlobGet::chunks(&blob.blob, 0, blob.size) {
        let chunk: BlobChunk =
            serde_json::from_value(rpc(&fixture, "silk.blob.get", serde_json::to_value(&get).unwrap()))
                .unwrap();
        assert!(chunk.len <= MAX_BLOB_CHUNK);
        assert_eq!(chunk.offset, bytes.len() as u64);
        assert_eq!(chunk.size, blob.size);
        bytes.extend(chunk.bytes().unwrap());
        calls += 1;
    }
    assert_eq!(calls, 3);
    assert_eq!(bytes, big.as_bytes(), "the chunks reassemble the body byte for byte");

    let over = rpc_error(
        &fixture,
        "silk.blob.get",
        json!({"hash": blob.blob, "offset": 0, "len": MAX_BLOB_CHUNK + 1}),
    );
    assert_eq!(over.code, RpcError::LIMIT);
    let unknown = blake3::hash(b"never stored").to_hex().to_string();
    let missing = rpc_error(&fixture, "silk.blob.get", json!({"hash": unknown, "offset": 0, "len": 16}));
    assert_eq!(missing.code, RpcError::UNKNOWN_BLOB);
}

#[test]
fn decisions_list_resolve_once_and_then_are_gone() {
    let fixture = fixture();
    agent(&fixture, &json!({}));
    let _run = fixture.runtime.runs.start(RunSpec::new("run-1").node("1").agent("tester")).unwrap();
    let ticket = fixture.runtime.decisions.open(DecisionRequest {
        id: "d1".into(),
        run_id: "run-1".into(),
        chain: vec!["tester".into()],
        tool: "write_file".into(),
        call_id: "call-1".into(),
        args_preview: "{\"path\": \"a.txt\"}".into(),
        floor: Floor::Mutating,
        risk: silk_core::toolbox::Risk::Medium,
        reason: "writes a file".into(),
    });

    let list = rpc(&fixture, "silk.decision.list", json!({}));
    let rows = list["decisions"].as_array().unwrap();
    assert_eq!(rows.len(), 1, "{list}");
    assert_eq!(rows[0]["id"], "d1");
    assert_eq!(rows[0]["uid"], "1");
    assert_eq!(rows[0]["tool"], "write_file · medium");
    let mine = rpc(&fixture, "silk.decision.list", json!({"uid": "1"}));
    assert_eq!(mine["decisions"].as_array().unwrap().len(), 1);
    let others = rpc(&fixture, "silk.decision.list", json!({"uid": "2"}));
    assert!(others["decisions"].as_array().unwrap().is_empty());

    let runs: RunList = serde_json::from_value(rpc(&fixture, "silk.run.list", json!({"uid": "1"}))).unwrap();
    assert_eq!(runs.runs[0].state, RunState::Waiting, "an open decision holds the run");

    rpc(&fixture, "silk.decision.resolve", json!({"id": "d1", "verdict": "deny", "note": "not now"}));
    assert_eq!(ticket.answered(), Some(Decision::Deny { reason: Some("not now".into()) }));
    let again = rpc_error(&fixture, "silk.decision.resolve", json!({"id": "d1", "verdict": "allow"}));
    assert_eq!(again.code, RpcError::NOT_FOUND);
    assert!(rpc(&fixture, "silk.decision.list", json!({}))["decisions"].as_array().unwrap().is_empty());
}

#[test]
fn questions_list_with_typed_answers_and_never_cross_approvals() {
    let fixture = fixture();
    agent(&fixture, &json!({}));
    let _run = fixture.runtime.runs.start(RunSpec::new("run-q").node("1").agent("Asker")).unwrap();
    assert!(!fixture.runtime.decisions.typed_answers());
    rpc(&fixture, "silk.decision.list", json!({}));
    assert!(!fixture.runtime.decisions.typed_answers(), "a plain list is not a typed-answer statement");
    rpc(&fixture, "silk.decision.list", json!({"typed_answers": true}));
    assert!(fixture.runtime.decisions.typed_answers(), "decision.list's flag marks this process");

    let question = fixture.runtime.decisions.open_question(QuestionRequest {
        id: "q1".into(),
        run_id: "run-q".into(),
        chain: vec!["Lead".into(), "Asker".into()],
        prompt: "Which branch?".into(),
        reason: Some("To know where to push.".into()),
        choices: Some(vec!["main".into(), "release".into()]),
    });
    let list = rpc(&fixture, "silk.decision.list", json!({}));
    let rows = list["decisions"].as_array().unwrap();
    assert_eq!(rows.len(), 1, "{list}");
    assert_eq!(rows[0]["id"], "q1");
    assert_eq!(rows[0]["uid"], "1");
    assert_eq!(rows[0]["agent"], "Asker");
    assert_eq!(rows[0]["tool"], "ask_user");
    assert_eq!(rows[0]["chain"], json!(["Lead", "Asker"]));
    assert_eq!(rows[0]["question"]["prompt"], "Which branch?");
    assert_eq!(rows[0]["question"]["reason"], "To know where to push.");
    assert_eq!(rows[0]["question"]["choices"], json!(["main", "release"]));
    let runs: RunList = serde_json::from_value(rpc(&fixture, "silk.run.list", json!({"uid": "1"}))).unwrap();
    assert_eq!(runs.runs[0].state, RunState::Waiting, "a question holds the run waiting too");

    // resolve refuses a question; answer refuses an approval.
    let resolve = rpc_error(&fixture, "silk.decision.resolve", json!({"id": "q1", "verdict": "allow"}));
    assert_eq!(resolve.code, RpcError::REFUSED);
    let blank = rpc_error(
        &fixture,
        "silk.decision.answer",
        json!({"id": "q1", "answer": {"kind": "text", "text": " \n\t "}}),
    );
    assert_eq!(blank.code, RpcError::INVALID_PARAMS);
    let long = "x".repeat(silk_core::decision::MAX_ANSWER_TEXT + 1);
    let over = rpc_error(
        &fixture,
        "silk.decision.answer",
        json!({"id": "q1", "answer": {"kind": "text", "text": long}}),
    );
    assert_eq!(over.code, RpcError::LIMIT);
    assert!(over.message.contains(&silk_core::decision::MAX_ANSWER_TEXT.to_string()), "{over:?}");
    assert!(fixture.runtime.decisions.questions().iter().any(|q| q.id == "q1"), "refusals leave it open");

    rpc(&fixture, "silk.decision.answer", json!({"id": "q1", "answer": {"kind": "text", "text": "release"}}));
    assert_eq!(
        question.answered(),
        Some(QuestionReply::Answered(QuestionAnswer::Text { text: "release".into() }))
    );
    assert!(rpc(&fixture, "silk.decision.list", json!({}))["decisions"].as_array().unwrap().is_empty());
    let missing =
        rpc_error(&fixture, "silk.decision.answer", json!({"id": "q1", "answer": {"kind": "declined"}}));
    assert_eq!(missing.code, RpcError::NOT_FOUND);

    let approval_ticket = fixture.runtime.decisions.open(DecisionRequest {
        id: "d1".into(),
        run_id: "run-q".into(),
        chain: vec!["Asker".into()],
        tool: "write_file".into(),
        call_id: "call-1".into(),
        args_preview: "{}".into(),
        floor: Floor::Mutating,
        risk: silk_core::toolbox::Risk::Medium,
        reason: "writes a file".into(),
    });
    let crossing =
        rpc_error(&fixture, "silk.decision.answer", json!({"id": "d1", "answer": {"kind": "declined"}}));
    assert_eq!(crossing.code, RpcError::REFUSED);
    assert!(fixture.runtime.decisions.list().iter().any(|d| d.id == "d1"), "approval stays open");

    let decline_me = fixture.runtime.decisions.open_question(QuestionRequest {
        id: "q2".into(),
        run_id: "run-q".into(),
        chain: vec!["Asker".into()],
        prompt: "Sure?".into(),
        reason: None,
        choices: None,
    });
    rpc(&fixture, "silk.decision.answer", json!({"id": "q2", "answer": {"kind": "declined"}}));
    assert_eq!(decline_me.answered(), Some(QuestionReply::Answered(QuestionAnswer::Declined)));
    rpc(&fixture, "silk.decision.resolve", json!({"id": "d1", "verdict": "allow"}));
    assert_eq!(approval_ticket.answered(), Some(Decision::AllowOnce));
}

#[test]
fn the_run_queue_lists_and_takes_actions() {
    let fixture = fixture();
    agent(&fixture, &json!({}));

    let idle: RunList = serde_json::from_value(rpc(&fixture, "silk.run.list", json!({}))).unwrap();
    assert_eq!(idle.runs.len(), 1);
    assert_eq!(idle.runs[0].uid, "1");
    assert_eq!(idle.runs[0].state, RunState::Idle);

    let _run = fixture.runtime.runs.start(RunSpec::new("run-1").node("1").agent("tester")).unwrap();
    rpc(&fixture, "silk.run.action", json!({"uid": "1", "action": {"action": "queue", "text": "first"}}));
    let submitted =
        rpc(&fixture, "silk.prompt.submit", json!({"uid": "1", "text": "second", "mode": "queue"}));
    assert_eq!(submitted["run"], "run-1");
    assert!(submitted["queued"].is_string(), "{submitted}");

    let running: RunList =
        serde_json::from_value(rpc(&fixture, "silk.run.list", json!({"uid": "1"}))).unwrap();
    let row = &running.runs[0];
    assert_eq!(row.state, RunState::Running);
    assert_eq!(row.run.as_deref(), Some("run-1"));
    assert_eq!(row.label, "tester");
    let texts: Vec<&str> = row.queue.iter().map(|item| item.text.as_str()).collect();
    assert_eq!(texts, ["first", "second"]);
    let (first, second) = (row.queue[0].id.clone(), row.queue[1].id.clone());

    rpc(
        &fixture,
        "silk.run.action",
        json!({"uid": "1", "action": {"action": "set_mode", "item": second, "mode": "steer"}}),
    );
    rpc(&fixture, "silk.run.action", json!({"uid": "1", "action": {"action": "remove", "item": first}}));
    let edited: RunList =
        serde_json::from_value(rpc(&fixture, "silk.run.list", json!({"uid": "1"}))).unwrap();
    assert_eq!(edited.runs[0].queue.len(), 1);
    assert_eq!(edited.runs[0].queue[0].id, second);
    assert_eq!(serde_json::to_value(edited.runs[0].queue[0].mode).unwrap(), "steer");

    let bad = rpc_error(
        &fixture,
        "silk.run.action",
        json!({"uid": "1", "action": {"action": "remove", "item": "x"}}),
    );
    assert_eq!(bad.code, RpcError::INVALID_PARAMS);

    rpc(&fixture, "silk.run.action", json!({"uid": "1", "action": {"action": "soft_stop"}}));
    let stopping: RunList =
        serde_json::from_value(rpc(&fixture, "silk.run.list", json!({"uid": "1"}))).unwrap();
    assert_eq!(stopping.runs[0].state, RunState::Stopping);

    // A node that has not run yet is unknown here: its message waits for it,
    // and the empty answer asks the window to start it.
    let first = rpc(&fixture, "silk.prompt.submit", json!({"uid": "9", "text": "hi", "mode": "send"}));
    assert!(first["run"].is_null() && first["queued"].is_null(), "{first}");
    rpc(&fixture, "silk.prompt.submit", json!({"uid": "9", "text": "there", "mode": "send"}));
    let ui = fixture.service.agent_ui();
    assert_eq!(ui.first_prompt("9").unwrap()["text"], "hi\n\nthere");
    assert_eq!(ui.first_prompt("9"), None, "it is taken once");
}

#[test]
fn grants_list_revoke_once_and_are_never_created_here() {
    let fixture = fixture();
    fixture
        .runtime
        .grants
        .grant_scoped("proj", "run-1", "read_file", Floor::ReadOnly, &Decision::AllowAlways, "human", "")
        .unwrap()
        .expect("an AllowAlways answer is a standing grant");

    let list = rpc(&fixture, "silk.grant.list", json!({}));
    let rows = list["grants"].as_array().unwrap();
    let row = rows.iter().find(|row| row["kind"] == "grant").unwrap_or_else(|| panic!("{list}"));
    assert_eq!(row["id"], "proj::read_file");
    assert_eq!(row["subject"], "proj");
    assert_eq!(row["scope"], "read_file");
    assert_eq!(row["enabled"], true);

    rpc(&fixture, "silk.grant.set", json!({"id": "proj::read_file", "enabled": true}));
    rpc(&fixture, "silk.grant.set", json!({"id": "proj::read_file", "enabled": false}));
    assert!(fixture.runtime.grants.all_grants().is_empty(), "disabling revokes");
    let again = rpc_error(&fixture, "silk.grant.set", json!({"id": "proj::read_file", "enabled": false}));
    assert_eq!(again.code, RpcError::NOT_FOUND);
    let create = rpc_error(&fixture, "silk.grant.set", json!({"id": "proj::write_file", "enabled": true}));
    assert_eq!(create.code, RpcError::REFUSED);
}

#[test]
fn silk_control_methods_answer_beside_the_agent_ui_ones() {
    let fixture = fixture();
    let status = rpc(&fixture, "silk.runtime.status", json!({}));
    assert!(status.is_object(), "{status}");
    let wrong = rpc_error(&fixture, "silk.no.such.method", json!({}));
    assert_eq!(wrong.code, RpcError::METHOD_NOT_FOUND);
    let outside = rpc_error(&fixture, "other.history.page", json!({}));
    assert_eq!(outside.code, RpcError::METHOD_NOT_FOUND);
}

#[test]
fn prompt_submit_without_doc_uid_emits_set_state_and_skips_node_trigger() {
    let fixture = fixture();
    agent(&fixture, &json!({}));

    let submitted =
        rpc(&fixture, "silk.prompt.submit", json!({"uid": "1", "text": "hello idle", "mode": "send"}));
    assert_eq!(submitted["run"], J::Null);
    assert_eq!(submitted["queued"], "next");

    let frames = fixture.captured_frames();
    assert!(
        frames.iter().all(|frame| frame["op"] != "control"),
        "must not send numeric instance id to node.trigger: {frames:?}"
    );
    let state_frame = frames
        .iter()
        .find(|frame| frame["op"] == "set_state" && frame["instance"] == 1)
        .unwrap_or_else(|| panic!("expected set_state for instance 1: {frames:?}"));
    let state_text = state_frame["state"].as_str().expect("state text");
    assert!(state_text.contains("hello idle"), "state should persist the queued prompt: {state_text}");
}

/// Weave drops a `set_state` that comes while the node computes nothing, so
/// the next compute brings the state from before the prompt.
#[test]
fn a_submitted_prompt_survives_a_host_that_still_has_the_old_state() {
    let fixture = fixture();
    let node = agent(&fixture, &json!({}));
    let old = node.state().to_string();
    drop(node.prepare(Some(&old)));

    rpc(&fixture, "silk.prompt.submit", json!({"uid": "1", "text": "second message", "mode": "send"}));

    let state = node.prepare(Some(&old)).kernel.get_state().to_string();
    assert!(state.contains("second message"), "{state}");
}

/// A picture goes up in pieces, into the prompt as a reference, and back to
/// the window as a row it can load.
#[test]
fn a_picture_travels_from_the_composer_to_the_transcript() {
    let fixture = fixture();
    let node = agent(&fixture, &json!({}));
    let mut bytes = silk_core::pictures::ONE_PIXEL.to_vec();
    bytes.extend(vec![3u8; MAX_BLOB_CHUNK as usize]);
    let put = |offset: u64| {
        serde_json::to_value(weave_contracts::agent_ui::BlobPut::piece("u1", "image/png", &bytes, offset))
            .unwrap()
    };
    let early = rpc_error(&fixture, "silk.blob.put", put(MAX_BLOB_CHUNK));
    assert_eq!(early.code, RpcError::LIMIT, "a piece with no beginning");
    let first = rpc(&fixture, "silk.blob.put", put(0));
    assert_eq!((&first["received"], &first["blob"]), (&json!(MAX_BLOB_CHUNK), &J::Null));
    let last = rpc(&fixture, "silk.blob.put", put(MAX_BLOB_CHUNK));
    let hash = last["blob"].as_str().expect("the hash").to_string();

    let attachment = json!({"name": "cat.png", "content":
        {"kind": "blob", "preview": "", "size": bytes.len(), "mime": "image/png", "blob": hash}});
    rpc(
        &fixture,
        "silk.prompt.submit",
        json!({"uid": "1", "text": "", "mode": "send", "attachments": [attachment]}),
    );
    let state = node.state().to_string();
    assert!(state.contains(&format!("![cat.png](blob:{hash}?type=image/png")), "{state}");

    // As the turn it becomes, it is a row and no text.
    let said = silk_core::pictures::put("cat.png", &bytes).unwrap().reference();
    agent(&fixture, &json!({"conv_id": "c", "history": [{"role": "user", "content": said}]}));
    let page: HistoryPage =
        serde_json::from_value(rpc(&fixture, "silk.history.page", json!({"uid": "1"}))).unwrap();
    let entry = page.entries.last().expect("the message");
    assert!(matches!(&entry.body, EntryBody::Message { content, .. } if content.shown().is_empty()));
    assert_eq!(entry.pictures[0].blob.as_str(), hash);
    let chunk: BlobChunk = serde_json::from_value(rpc(
        &fixture,
        "silk.blob.get",
        json!({"hash": hash, "offset": 0, "len": MAX_BLOB_CHUNK}),
    ))
    .unwrap();
    assert_eq!(chunk.size, bytes.len() as u64);

    let wrong = weave_contracts::agent_ui::BlobPut::piece("u2", "image/png", b"no picture", 0);
    let refused = rpc_error(&fixture, "silk.blob.put", serde_json::to_value(wrong).unwrap());
    assert_eq!(refused.code, RpcError::REFUSED);
}

#[test]
fn prompt_submit_with_doc_uid_triggers_document_node_and_propagates_errors() {
    let fixture = fixture();
    fixture.service.nodes().get_or_insert(7, "silk.agent", || {
        Arc::new(
            SilkNode::new("silk.agent", "node-abc", 7, kinds::make("silk.agent").unwrap())
                .with_doc_uid(Some("node-abc".into())),
        )
    });

    // Responder that replies to control requests once they appear on the pipe.
    let answer_next = |fixture: &Fixture, response: J| {
        let frames = Arc::clone(&fixture.frames);
        let channel = Arc::clone(&fixture.channel);
        let start = fixture.captured_frames().len();
        std::thread::spawn(move || {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while std::time::Instant::now() < deadline {
                let bytes = frames.lock().unwrap().clone();
                let mut cursor = std::io::Cursor::new(bytes);
                let mut seen = Vec::new();
                while let Ok(Some((header, _))) = weave_node::wire::read_frame(&mut cursor) {
                    seen.push(header);
                }
                if let Some(req) = seen[start..].iter().find(|f| f["op"] == "control") {
                    let id = req["id"].as_u64().unwrap();
                    channel.deliver(id, response);
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        })
    };

    let ok_responder = answer_next(&fixture, json!({"jsonrpc": "2.0", "id": 1, "result": {}}));
    let submitted =
        rpc(&fixture, "silk.prompt.submit", json!({"uid": "node-abc", "text": "first", "mode": "send"}));
    ok_responder.join().unwrap();
    assert_eq!(submitted["run"], J::Null);
    assert_eq!(submitted["queued"], "next");

    let frames = fixture.captured_frames();
    let trigger = frames
        .iter()
        .find(|f| f["op"] == "control" && f["request"]["method"] == "node.trigger")
        .unwrap_or_else(|| panic!("expected node.trigger control frame: {frames:?}"));
    assert_eq!(trigger["request"]["params"]["uid"], "node-abc");
    assert!(frames.iter().any(|f| f["op"] == "set_state" && f["instance"] == 7));

    let err_responder = answer_next(
        &fixture,
        json!({"jsonrpc": "2.0", "id": 2, "error": {"code": -32000, "message": "boom"}}),
    );
    let err = rpc_error(
        &fixture,
        "silk.prompt.submit",
        json!({"uid": "node-abc", "text": "second", "mode": "send"}),
    );
    err_responder.join().unwrap();
    assert_eq!(err.code, -32000);
    assert!(err.message.contains("boom"), "{err:?}");

    let refused = answer_next(
        &fixture,
        json!({"jsonrpc": "2.0", "id": 3, "error": {"code": -32001, "message": "not granted"}}),
    );
    let submitted =
        rpc(&fixture, "silk.prompt.submit", json!({"uid": "node-abc", "text": "third", "mode": "send"}));
    refused.join().unwrap();
    assert_eq!(submitted, json!({}), "a host that lets no plugin run nodes is asked to start it itself");
}

#[test]
fn decision_resolve_flushes_coalesced_text_before_decisions_display() {
    use silk_nodes::DetachedLive;
    use silk_weave::live::{CoalescingDetachedLive, FrameTarget, CHAT};
    use silk_weave::AgentUiView;
    use weave_contracts::agent_ui::DECISIONS_DISPLAY;

    let fixture = fixture();
    let node = agent(&fixture, &json!({}));
    let out = Out::new(Box::new(SharedBuf(Arc::clone(&fixture.frames))));
    let target = Arc::new(FrameTarget::new(out.clone(), 1));
    out.send(&json!({"op": "detached", "instance": 1}), &[]);
    target.open();
    let view: Arc<dyn silk_weave::LiveTarget> = Arc::new(AgentUiView::new(
        target.clone(),
        "1",
        Arc::clone(&fixture.runtime),
        Arc::new(silk_weave::BlobStore::new()),
    ));
    let coalescer =
        Arc::new(CoalescingDetachedLive::with_window(Arc::clone(&view), std::time::Duration::from_secs(60)));
    // Buffer chat text that would stay held in the coalescer for 60 s.
    coalescer.display(CHAT, json!("buffered text"));
    {
        let mut live = node.live();
        live.target = Some(target);
        live.coalescer = Some(coalescer);
        live.view = Some(view);
    }

    let _run = fixture.runtime.runs.start(RunSpec::new("run-1").node("1").agent("tester")).unwrap();
    let _ticket = fixture.runtime.decisions.open(DecisionRequest {
        id: "d-flush".into(),
        run_id: "run-1".into(),
        chain: vec!["tester".into()],
        tool: "write_file".into(),
        call_id: "call-1".into(),
        args_preview: "{}".into(),
        floor: Floor::Mutating,
        risk: silk_core::toolbox::Risk::Medium,
        reason: "writes".into(),
    });
    rpc(&fixture, "silk.decision.resolve", json!({"id": "d-flush", "verdict": "allow"}));

    let frames = fixture.captured_frames();
    let chat_pos = frames
        .iter()
        .position(|f| f["op"] == "display" && f["name"] == CHAT)
        .unwrap_or_else(|| panic!("expected flushed chat display before decisions: {frames:?}"));
    let decisions_pos = frames
        .iter()
        .position(|f| f["op"] == "display" && f["name"] == DECISIONS_DISPLAY)
        .unwrap_or_else(|| panic!("expected decisions display: {frames:?}"));
    assert!(chat_pos < decisions_pos, "chat text must flush before decisions: {frames:?}");
}

#[test]
fn an_open_question_shows_the_agent_waiting_and_clears_after_the_answer() {
    let fixture = fixture();
    let node = agent(&fixture, &json!({}));
    let live = attach_live(&fixture, &node);
    live.progress(0.0, Some("using ask_user"));
    let _run = fixture.runtime.runs.start(RunSpec::new("run-q").node("1").agent("Asker")).unwrap();
    let _question = fixture.runtime.decisions.open_question(QuestionRequest {
        id: "q-open".into(),
        run_id: "run-q".into(),
        chain: vec!["Asker".into()],
        prompt: "Which branch?".into(),
        reason: Some("To know where to push.".into()),
        choices: Some(vec!["main".into(), "release".into()]),
    });

    wait_until("the node's question display and waiting progress", || {
        let shown = decisions_frames(&fixture, "1");
        let waiting = progress_messages(&fixture).last().is_some_and(|m| m == "waiting for an answer");
        waiting
            && shown.last().is_some_and(|value| {
                value["pending"].as_array().is_some_and(|pending| {
                    pending.iter().any(|row| {
                        row["id"] == "q-open"
                            && row["question"]["prompt"] == "Which branch?"
                            && row["question"]["choices"] == json!(["main", "release"])
                    })
                })
            })
    });
    assert_eq!(run_state(&fixture, "1"), RunState::Waiting, "the open question holds the run waiting");
    let decisions = rpc(&fixture, "silk.decision.list", json!({"uid": "1"}));
    assert_eq!(decisions["decisions"][0]["id"], "q-open");
    let frames = fixture.captured_frames();
    assert!(
        !frames.iter().any(|frame| frame["op"] == "display" && frame["name"] == "decision"),
        "a question never fills the approval control: {frames:?}"
    );

    rpc(
        &fixture,
        "silk.decision.answer",
        json!({"id": "q-open", "answer": {"kind": "text", "text": "release"}}),
    );
    wait_until("the empty decisions display and restored progress", || {
        decisions_frames(&fixture, "1").last().is_some_and(|value| value["pending"] == json!([]))
            && progress_messages(&fixture).last().is_some_and(|m| m == "using ask_user")
    });
    assert_eq!(run_state(&fixture, "1"), RunState::Running, "with the question gone the run runs again");
}

#[test]
fn a_withdrawn_question_clears_the_agent_and_restores_progress() {
    let fixture = fixture();
    let node = agent(&fixture, &json!({}));
    let live = attach_live(&fixture, &node);
    live.progress(0.0, Some("using ask_user"));
    let _run = fixture.runtime.runs.start(RunSpec::new("run-w").node("1").agent("Asker")).unwrap();
    let ticket = fixture.runtime.decisions.open_question(QuestionRequest {
        id: "q-gone".into(),
        run_id: "run-w".into(),
        chain: vec!["Asker".into()],
        prompt: "Still there?".into(),
        reason: None,
        choices: None,
    });
    wait_until("the question's waiting display", || {
        decisions_frames(&fixture, "1")
            .last()
            .is_some_and(|value| value["pending"].as_array().is_some_and(|p| !p.is_empty()))
            && progress_messages(&fixture).last().is_some_and(|m| m == "waiting for an answer")
    });
    drop(ticket);
    wait_until("the withdrawn question's empty display", || {
        decisions_frames(&fixture, "1").last().is_some_and(|value| value["pending"] == json!([]))
            && progress_messages(&fixture).last().is_some_and(|m| m == "using ask_user")
    });
    assert_eq!(run_state(&fixture, "1"), RunState::Running);
}

/// A lead orchestrator node with a delegated worker run under it.
fn orchestrator_with_worker(fixture: &Fixture) -> (Arc<silk_weave::live::CoalescingDetachedLive>, RunSpec) {
    let node = fixture.service.nodes().get_or_insert(1, "silk.orchestrator", || {
        Arc::new(SilkNode::new("silk.orchestrator", "lead", 1, kinds::make("silk.orchestrator").unwrap()))
    });
    drop(node.prepare(Some(&json!({}).to_string())));
    let live = attach_live(fixture, &node);
    (live, RunSpec::new("run-lead").node("lead").agent("Lead"))
}

#[test]
fn a_delegated_workers_question_waits_on_the_leads_uid() {
    let fixture = fixture();
    let (live, lead_spec) = orchestrator_with_worker(&fixture);
    live.progress(0.0, Some("using delegate"));
    let lead = fixture.runtime.runs.start(lead_spec).unwrap();
    let worker_id = "delegate-run-lead-researcher";
    let _worker = fixture
        .runtime
        .runs
        .start(RunSpec::new(worker_id).agent("researcher").child_of(lead.control().clone(), "Researcher"))
        .unwrap();
    let _question = fixture.runtime.decisions.open_question(QuestionRequest {
        id: "q-worker".into(),
        run_id: worker_id.into(),
        chain: vec!["Lead".into(), "Researcher".into()],
        prompt: "Which branch?".into(),
        reason: None,
        choices: None,
    });

    wait_until("the lead's decisions display for the worker's question", || {
        let shown = decisions_frames(&fixture, "lead");
        progress_messages(&fixture).last().is_some_and(|m| m == "waiting for an answer")
            && shown.last().is_some_and(|value| {
                value["pending"].as_array().is_some_and(|pending| {
                    pending.iter().any(|row| {
                        row["id"] == "q-worker"
                            && row["uid"] == "lead"
                            && row["agent"] == "researcher"
                            && row["chain"] == json!(["Lead", "Researcher"])
                    })
                })
            })
    });
    assert_eq!(run_state(&fixture, "lead"), RunState::Waiting, "the lead shows its worker's wait");
    let on_lead = rpc(&fixture, "silk.decision.list", json!({"uid": "lead"}));
    assert_eq!(on_lead["decisions"][0]["id"], "q-worker");
    let on_worker = rpc(&fixture, "silk.decision.list", json!({"uid": worker_id}));
    assert!(on_worker["decisions"].as_array().unwrap().is_empty(), "the worker's run id is not its owner");

    rpc(&fixture, "silk.decision.answer", json!({"id": "q-worker", "answer": {"kind": "declined"}}));
    wait_until("the lead's empty display after the worker's decline", || {
        decisions_frames(&fixture, "lead").last().is_some_and(|value| value["pending"] == json!([]))
            && progress_messages(&fixture).last().is_some_and(|m| m == "using delegate")
    });
    assert_eq!(run_state(&fixture, "lead"), RunState::Running);
}

#[test]
fn a_delegated_workers_approval_waits_on_the_leads_uid() {
    let fixture = fixture();
    let (live, lead_spec) = orchestrator_with_worker(&fixture);
    live.progress(0.0, Some("using delegate"));
    let lead = fixture.runtime.runs.start(lead_spec).unwrap();
    let worker_id = "delegate-run-lead-writer";
    let _worker = fixture
        .runtime
        .runs
        .start(RunSpec::new(worker_id).agent("writer").child_of(lead.control().clone(), "Writer"))
        .unwrap();
    let _approval = fixture.runtime.decisions.open(DecisionRequest {
        id: "d-worker".into(),
        run_id: worker_id.into(),
        chain: vec!["Lead".into(), "Writer".into()],
        tool: "write_file".into(),
        call_id: "call-1".into(),
        args_preview: "{}".into(),
        floor: Floor::Mutating,
        risk: silk_core::toolbox::Risk::Medium,
        reason: "writes a file".into(),
    });

    wait_until("the lead's decisions display for the worker's approval", || {
        let shown = decisions_frames(&fixture, "lead");
        progress_messages(&fixture).last().is_some_and(|m| m == "waiting for an answer")
            && shown.last().is_some_and(|value| {
                value["pending"].as_array().is_some_and(|pending| {
                    pending.iter().any(|row| {
                        row["id"] == "d-worker"
                            && row["uid"] == "lead"
                            && row["agent"] == "writer"
                            && row["chain"] == json!(["Lead", "Writer"])
                            && row["question"].is_null()
                    })
                })
            })
    });
    assert_eq!(run_state(&fixture, "lead"), RunState::Waiting, "the lead shows its worker's approval");
    let on_lead = rpc(&fixture, "silk.decision.list", json!({"uid": "lead"}));
    assert_eq!(on_lead["decisions"][0]["id"], "d-worker");
    let on_worker = rpc(&fixture, "silk.decision.list", json!({"uid": worker_id}));
    assert!(on_worker["decisions"].as_array().unwrap().is_empty(), "the worker's run id is not its owner");

    rpc(&fixture, "silk.decision.resolve", json!({"id": "d-worker", "verdict": "allow"}));
    wait_until("the lead's empty display after the approval", || {
        decisions_frames(&fixture, "lead").last().is_some_and(|value| value["pending"] == json!([]))
            && progress_messages(&fixture).last().is_some_and(|m| m == "using delegate")
    });
    assert_eq!(run_state(&fixture, "lead"), RunState::Running);
}

#[test]
fn an_acp_agents_own_permission_request_shows_once_and_clears() {
    let fixture = fixture();
    let node = acp_agent(&fixture, &json!({}));
    let live = attach_live(&fixture, &node);
    live.progress(0.0, Some("using write_file"));
    let _run = fixture.runtime.runs.start(RunSpec::new("acp-perm").node("acp").agent("Custom")).unwrap();
    let _approval = fixture.runtime.decisions.open(DecisionRequest {
        id: "d-acp".into(),
        run_id: "acp-perm".into(),
        chain: vec!["ACP".into()],
        tool: "write_file".into(),
        call_id: "call-1".into(),
        args_preview: "{}".into(),
        floor: Floor::Mutating,
        risk: silk_core::toolbox::Risk::Medium,
        reason: "the agent asks to write".into(),
    });
    let shows = |value: &J| {
        value["pending"].as_array().is_some_and(|pending| pending.iter().any(|row| row["id"] == "d-acp"))
    };
    wait_until("the ACP permission request on its node", || {
        decisions_frames(&fixture, "acp").last().is_some_and(|value| {
            value["pending"].as_array().is_some_and(|pending| {
                pending.iter().any(|row| {
                    row["id"] == "d-acp"
                        && row["uid"] == "acp"
                        && row["agent"] == "Custom"
                        && row["chain"] == json!(["ACP"])
                        && row["question"].is_null()
                })
            })
        })
    });
    assert_eq!(run_state(&fixture, "acp"), RunState::Waiting);
    assert_eq!(decisions_frames(&fixture, "acp").iter().filter(|value| shows(value)).count(), 1);

    rpc(&fixture, "silk.decision.resolve", json!({"id": "d-acp", "verdict": "allow"}));
    wait_until("the cleared ACP decisions display", || {
        decisions_frames(&fixture, "acp").last().is_some_and(|value| value["pending"] == json!([]))
    });
    assert_eq!(run_state(&fixture, "acp"), RunState::Running);
    let frames = decisions_frames(&fixture, "acp");
    assert_eq!(frames.iter().filter(|value| shows(value)).count(), 1, "the request was shown exactly once");
    assert_eq!(frames.last().unwrap()["pending"], json!([]));
}

#[test]
fn a_coding_agent_leads_delegated_workers_question_waits_on_its_uid() {
    let fixture = fixture();
    let node = acp_agent(&fixture, &json!({}));
    let live = attach_live(&fixture, &node);
    live.progress(0.0, Some("using delegate"));
    let lead = fixture.runtime.runs.start(RunSpec::new("acp-lead").node("acp").agent("Custom")).unwrap();
    let worker_id = "delegate-acp-lead-coder";
    let _worker = fixture
        .runtime
        .runs
        .start(RunSpec::new(worker_id).agent("coder").child_of(lead.control().clone(), "Coder"))
        .unwrap();
    let _question = fixture.runtime.decisions.open_question(QuestionRequest {
        id: "q-acp-worker".into(),
        run_id: worker_id.into(),
        chain: vec!["Lead".into(), "Coder".into()],
        prompt: "Which branch?".into(),
        reason: None,
        choices: None,
    });
    wait_until("the ACP lead's decisions display for its coding-agent worker", || {
        let shown = decisions_frames(&fixture, "acp");
        progress_messages(&fixture).last().is_some_and(|m| m == "waiting for an answer")
            && shown.last().is_some_and(|value| {
                value["pending"].as_array().is_some_and(|pending| {
                    pending.iter().any(|row| {
                        row["id"] == "q-acp-worker"
                            && row["uid"] == "acp"
                            && row["agent"] == "coder"
                            && row["chain"] == json!(["Lead", "Coder"])
                    })
                })
            })
    });
    assert_eq!(run_state(&fixture, "acp"), RunState::Waiting);
    rpc(&fixture, "silk.decision.answer", json!({"id": "q-acp-worker", "answer": {"kind": "declined"}}));
    wait_until("the ACP lead's empty display after the worker's decline", || {
        decisions_frames(&fixture, "acp").last().is_some_and(|value| value["pending"] == json!([]))
            && progress_messages(&fixture).last().is_some_and(|m| m == "using delegate")
    });
    assert_eq!(run_state(&fixture, "acp"), RunState::Running);
}

#[test]
fn conversation_pages_and_edits_round_trip_over_rpc() {
    let fixture = fixture();
    let node = agent(
        &fixture,
        &json!({
            "conv_id": "main",
            "session_id": "session-0",
            "history": [
                {"id": "u1", "at": "2026-01-01T00:00:00Z", "role": "user", "content": "first"},
                {"id": "a1", "at": "2026-01-01T00:00:01Z", "role": "assistant", "content": "answer"},
                {"id": "u2", "at": "2026-01-01T00:00:02Z", "role": "user", "content": "second"},
                {"id": "a2", "at": "2026-01-01T00:00:03Z", "role": "assistant", "content": "later"}
            ]
        }),
    );
    let old = node.state().to_string();
    drop(node.prepare(Some(&old)));

    let page: HistoryPage =
        serde_json::from_value(rpc(&fixture, "silk.history.page", json!({"uid": "1"}))).unwrap();
    assert_eq!(page.session, "main");
    assert_eq!(
        page.entries.iter().map(|entry| entry.id.as_str()).collect::<Vec<_>>(),
        ["u1", "a1", "u2", "a2"]
    );
    assert_eq!(page.entries[0].at.as_deref(), Some("2026-01-01T00:00:00Z"));

    let fork = rpc(&fixture, "silk.session.edit", json!({"uid": "1", "edit": {"op": "fork", "entry": "u2"}}));
    assert_eq!(fork["draft"], "second");
    let forked = fork["tree"]["current"].as_str().expect("the new current branch").to_string();
    assert_ne!(forked, "main");
    assert_eq!(fork["tree"]["branches"].as_array().unwrap().len(), 2);
    let page: HistoryPage =
        serde_json::from_value(rpc(&fixture, "silk.history.page", json!({"uid": "1"}))).unwrap();
    assert_eq!(page.session, forked);
    assert_eq!(page.entries.iter().map(|entry| entry.id.as_str()).collect::<Vec<_>>(), ["u1", "a1"]);

    // The host may have dropped set_state and still hold the pre-fork snapshot.
    let survived = node.prepare(Some(&old)).kernel.get_state();
    assert_eq!(
        survived["conv_id"].as_str(),
        Some(forked.as_str()),
        "the older host state does not undo the fork: {survived}"
    );

    let switched =
        rpc(&fixture, "silk.session.edit", json!({"uid": "1", "edit": {"op": "switch", "session": "main"}}));
    assert_eq!(switched["tree"]["current"], "main");
    let rewound =
        rpc(&fixture, "silk.session.edit", json!({"uid": "1", "edit": {"op": "rewind", "entry": "u2"}}));
    assert_eq!(rewound["draft"], "second");
    let page: HistoryPage =
        serde_json::from_value(rpc(&fixture, "silk.history.page", json!({"uid": "1"}))).unwrap();
    assert_eq!(page.entries.len(), 2);

    rpc(&fixture, "silk.session.edit", json!({"uid": "1", "edit": {"op": "remove", "session": forked}}));
    let tree = rpc(&fixture, "silk.session.tree", json!({"uid": "1"}));
    assert_eq!(tree["branches"].as_array().unwrap().len(), 1);
    let current = rpc_error(
        &fixture,
        "silk.session.edit",
        json!({"uid": "1", "edit": {"op": "remove", "session": "main"}}),
    );
    assert_eq!(current.code, RpcError::REFUSED);
    let missing = rpc_error(
        &fixture,
        "silk.session.edit",
        json!({"uid": "1", "edit": {"op": "switch", "session": "missing"}}),
    );
    assert_eq!(missing.code, RpcError::NOT_FOUND);
}

#[test]
fn a_conversation_edit_is_refused_while_the_node_is_live() {
    let fixture = fixture();
    let node = agent(
        &fixture,
        &json!({"conv_id": "main", "history": [{"id": "u1", "role": "user", "content": "first"}]}),
    );
    node.live().token = Some("run-1".to_string());
    let error = rpc_error(
        &fixture,
        "silk.session.edit",
        json!({"uid": "1", "edit": {"op": "rewind", "entry": "u1"}}),
    );
    assert_eq!(error.code, RpcError::REFUSED);
    assert_eq!(error.message, "wait until the agent is done, or stop it first");
    node.live().token = None;
    assert_eq!(node.state()["history"].as_array().unwrap().len(), 1);
}

#[test]
fn run_rows_and_option_picks_come_from_the_shared_talk() {
    let fixture = fixture();
    let node = agent(&fixture, &json!({"conv_id": "main"}));
    let talk = {
        let slot = node.kernel();
        slot.kernel.talk().expect("silk.agent has a shared talk")
    };
    {
        let mut held = talk.lock().unwrap();
        held.model = Some("Large".to_string());
        held.current_mut().usage = Some(serde_json::from_value(json!({"used": 30, "size": 1000})).unwrap());
        held.options = serde_json::from_value(json!([{
            "id": "effort",
            "label": "Effort",
            "value": "low",
            "choices": [
                {"value": "low", "label": "Low"},
                {"value": "high", "label": "High"}
            ]
        }]))
        .unwrap();
        held.cursors = true;
    }

    let listed: RunList =
        serde_json::from_value(rpc(&fixture, "silk.run.list", json!({"uid": "1"}))).unwrap();
    let row = &listed.runs[0];
    assert_eq!(row.context, Some(weave_contracts::agent_ui::ContextUse { used: 30, size: Some(1000) }));
    assert_eq!(row.model.as_deref(), Some("Large"));
    assert_eq!(row.options[0].value, "low");
    assert_eq!(
        row.abilities,
        weave_contracts::agent_ui::Abilities { fork: true, rewind: true, as_text: false }
    );

    let options = rpc(&fixture, "silk.agent.options", json!({"uid": "1"}));
    assert_eq!(options["options"][0]["value"], "low");
    rpc(
        &fixture,
        "silk.run.action",
        json!({"uid": "1", "action": {"action": "set_option", "option": "effort", "value": "high"}}),
    );
    let options = rpc(&fixture, "silk.agent.options", json!({"uid": "1"}));
    assert_eq!(options["options"][0]["value"], "high");
    rpc(
        &fixture,
        "silk.run.action",
        json!({"uid": "1", "action": {"action": "set_option", "option": "effort", "value": ""}}),
    );
    let options = rpc(&fixture, "silk.agent.options", json!({"uid": "1"}));
    assert_eq!(options["options"][0]["value"], "low", "an empty pick restores the agent's own value");
    let missing = rpc_error(
        &fixture,
        "silk.run.action",
        json!({"uid": "1", "action": {"action": "set_option", "option": "missing", "value": "x"}}),
    );
    assert_eq!(missing.code, RpcError::NOT_FOUND);

    let early = rpc_error(
        &fixture,
        "silk.agent.options",
        json!({"uid": "9", "kind": "silk.acp_agent", "settings": {"agent": "claude"}}),
    );
    assert_eq!(early.code, RpcError::REFUSED);
    assert!(early.message.contains("no agent"), "{early:?}");
    let custom = rpc_error(
        &fixture,
        "silk.agent.options",
        json!({"uid": "9", "kind": "silk.agent", "settings": {"agent": "custom"}}),
    );
    assert_eq!(custom.code, RpcError::REFUSED);

    rpc(
        &fixture,
        "silk.run.action",
        json!({"uid": "9", "action": {"action": "set_option", "option": "effort", "value": "high"}}),
    );
    let first = fixture.service.nodes().get_or_insert(9, "silk.agent", || {
        Arc::new(SilkNode::new("silk.agent", "9", 9, kinds::make("silk.agent").unwrap()))
    });
    {
        let mut slot = first.kernel();
        fixture.service.agent_ui().apply_first_options("9", slot.kernel.as_mut());
    }
    let first_talk = {
        let slot = first.kernel();
        slot.kernel.talk().expect("the first node has a talk")
    };
    assert_eq!(first_talk.lock().unwrap().picks.get("effort").map(String::as_str), Some("high"));
}

#[test]
fn the_panel_reads_and_picks_while_a_run_holds_the_node() {
    let fixture = fixture();
    let node = agent(&fixture, &json!({"conv_id": "c", "history": [{"role": "user", "content": "one"}]}));
    // A run in one call holds the kernel until it ends.
    let held = node.kernel();
    let (tx, answers) = std::sync::mpsc::channel();
    let service = fixture.service.clone();
    std::thread::spawn(move || {
        for (method, params) in [
            ("silk.run.list", json!({})),
            ("silk.session.tree", json!({"uid": "1"})),
            ("silk.history.page", json!({"uid": "1"})),
            ("silk.agent.options", json!({"uid": "1"})),
            (
                "silk.run.action",
                json!({"uid": "1", "action": {"action": "set_option", "option": "effort", "value": "high"}}),
            ),
        ] {
            let _ = tx.send((method, service.rpc(method, &params)));
        }
    });
    for _ in 0..5 {
        let (method, answer) =
            answers.recv_timeout(std::time::Duration::from_secs(10)).expect("a call waits for the run");
        assert!(answer.is_ok(), "{method}: {answer:?}");
    }
    let edit = rpc_error(
        &fixture,
        "silk.session.edit",
        json!({"uid": "1", "edit": {"op": "rewind", "entry": "h0"}}),
    );
    assert_eq!(edit.code, RpcError::REFUSED);
    drop(held);
}

#[test]
fn a_pick_after_a_run_is_not_undone_by_the_runs_state() {
    let fixture = fixture();
    let node = acp_agent(&fixture, &json!({"conv_id": "c", "history": []}));
    node.park_finished_state(node.talk().unwrap().lock().unwrap().to_state());
    rpc(
        &fixture,
        "silk.run.action",
        json!({"uid": node.uid, "action": {"action": "set_option", "option": "model", "value": "opus"}}),
    );
    assert_eq!(node.state()["picks"]["model"], "opus");
}

#[test]
fn an_old_saved_history_gets_the_same_page_ids_on_every_read() {
    let fixture = fixture();
    agent(
        &fixture,
        &json!({
            "conv_id": "old",
            "history": [
                {"role": "user", "content": "one"},
                {"role": "assistant", "content": "two"}
            ]
        }),
    );
    for _ in 0..2 {
        let page: HistoryPage =
            serde_json::from_value(rpc(&fixture, "silk.history.page", json!({"uid": "1"}))).unwrap();
        assert_eq!(page.entries.iter().map(|entry| entry.id.as_str()).collect::<Vec<_>>(), ["h0", "h1"]);
    }
}

#[test]
fn a_ledger_session_is_understood_but_the_page_names_its_branch() {
    use silk_ledger::registry::LedgerKind;
    use silk_ledger::transcript::{Links, TranscriptLedger};

    let fixture = fixture();
    let project = tempfile::tempdir().unwrap();
    let (conv, first_row, second_row) = fixture.runtime.handle().block_on(async {
        let path = LedgerKind::Transcript.path_in(project.path());
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let ledger = TranscriptLedger::open_at(&fixture.runtime.ledgers, &path).await.unwrap();
        let conv = ledger.create("Conversation", "tester").await.unwrap();
        let first = ledger
            .append(
                &conv,
                json!({
                    "id": "turn-1",
                    "at": "2026-01-01T00:00:00Z",
                    "role": "user",
                    "content": "first"
                })
                .as_object()
                .unwrap()
                .clone(),
                Links { run_id: None, files: &[] },
            )
            .await
            .unwrap();
        let second = ledger
            .append(
                &conv,
                json!({"role": "assistant", "content": "second"}).as_object().unwrap().clone(),
                Links { run_id: None, files: &[] },
            )
            .await
            .unwrap();
        (conv, first, second)
    });
    let node = agent(
        &fixture,
        &json!({
            "conv_id": "branch-1",
            "session_id": "session-0",
            "history": [],
            "ledger_root": project.path().display().to_string(),
            "ledger_conv_id": conv,
            "persisted_turns": 2
        }),
    );

    for session in [J::Null, json!(conv)] {
        let page: HistoryPage = serde_json::from_value(rpc(
            &fixture,
            "silk.history.page",
            json!({"uid": "1", "session": session}),
        ))
        .unwrap();
        assert_eq!(page.session, "branch-1");
        assert_eq!(page.entries.len(), 2);
        assert_eq!(page.entries[0].id, "turn-1", "the turn's stable id wins over the row id {first_row}");
        assert_eq!(page.entries[0].at.as_deref(), Some("2026-01-01T00:00:00Z"));
        assert_eq!(page.entries[1].id, second_row, "a turn without an id takes its ledger row id");
        assert!(page.entries[1].at.is_some());
    }
    let restored = node.state();
    assert_eq!(restored["history"][0]["id"], "turn-1");
    assert_eq!(restored["history"][1]["id"], json!(second_row));
    assert_eq!(restored["ledger_row_ids"], json!(true));
    let fork =
        rpc(&fixture, "silk.session.edit", json!({"uid": "1", "edit": {"op": "fork", "entry": "turn-1"}}));
    assert_eq!(fork["draft"], "first");
    assert_eq!(fork["tree"]["branches"].as_array().unwrap().len(), 2);
    let edited = node.state();
    assert!(edited["history"].as_array().unwrap().is_empty());
    let fork_ledger = edited["ledger_conv_id"].as_str().expect("the ledger fork succeeded");
    assert_ne!(fork_ledger, conv);

    let missing = rpc_error(&fixture, "silk.history.page", json!({"uid": "1", "session": "no-such-session"}));
    assert_eq!(missing.code, RpcError::NOT_FOUND);
}

#[test]
fn a_legacy_nonempty_history_adopts_ledger_ids_before_an_rpc_edit() {
    use silk_ledger::registry::LedgerKind;
    use silk_ledger::transcript::{Links, TranscriptLedger};

    let fixture = fixture();
    let project = tempfile::tempdir().unwrap();
    let (conv, first_row, second_row) = fixture.runtime.handle().block_on(async {
        let path = LedgerKind::Transcript.path_in(project.path());
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let ledger = TranscriptLedger::open_at(&fixture.runtime.ledgers, &path).await.unwrap();
        let conv = ledger.create("Conversation", "tester").await.unwrap();
        let first = ledger
            .append(
                &conv,
                json!({"role": "user", "content": "first"}).as_object().unwrap().clone(),
                Links { run_id: None, files: &[] },
            )
            .await
            .unwrap();
        let second = ledger
            .append(
                &conv,
                json!({"role": "assistant", "content": "second"}).as_object().unwrap().clone(),
                Links { run_id: None, files: &[] },
            )
            .await
            .unwrap();
        (conv, first, second)
    });
    let node = agent(
        &fixture,
        &json!({
            "conv_id": "branch-old",
            "session_id": "session-0",
            "history": [
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": "second"}
            ],
            "ledger_root": project.path().display().to_string(),
            "ledger_conv_id": conv,
            "persisted_turns": 2
        }),
    );

    let page: HistoryPage =
        serde_json::from_value(rpc(&fixture, "silk.history.page", json!({"uid": "1"}))).unwrap();
    assert_eq!(page.entries[0].id, first_row);
    assert_eq!(page.entries[1].id, second_row);
    let restored = node.state();
    assert_eq!(restored["history"][0]["id"].as_str(), Some(first_row.as_str()));
    assert_eq!(restored["history"][1]["id"].as_str(), Some(second_row.as_str()));
    assert_eq!(restored["ledger_row_ids"], json!(true));

    let fork = rpc(
        &fixture,
        "silk.session.edit",
        json!({"uid": "1", "edit": {"op": "fork", "entry": second_row.clone()}}),
    );
    assert!(fork.get("draft").is_none(), "{fork}");
    assert_eq!(fork["tree"]["branches"].as_array().unwrap().len(), 2);
    let forked = fork["tree"]["current"].as_str().unwrap().to_string();
    assert_ne!(forked, "branch-old");
    let edited = node.state();
    assert_eq!(edited["history"].as_array().unwrap().len(), 2);
    assert_eq!(edited["history"][0]["id"].as_str(), Some(first_row.as_str()));
    assert_eq!(edited["history"][1]["id"].as_str(), Some(second_row.as_str()));
    let fork_ledger = edited["ledger_conv_id"].as_str().expect("the ledger fork succeeded");
    assert_ne!(fork_ledger, conv);

    let parent: HistoryPage = serde_json::from_value(rpc(
        &fixture,
        "silk.history.page",
        json!({"uid": "1", "session": "branch-old"}),
    ))
    .unwrap();
    assert_eq!(parent.entries[0].id, first_row);
    assert_eq!(parent.entries[1].id, second_row);
}

#[test]
fn acp_history_and_run_rows_come_from_the_shared_talk() {
    let fixture = fixture();
    let node = acp_agent(
        &fixture,
        &json!({"conv_id": "main", "history": [], "session": "s1", "agent": "custom x", "cwd": "/w"}),
    );
    let talk = {
        let slot = node.kernel();
        slot.kernel.talk().expect("the ACP node has a shared talk")
    };
    {
        let mut held = talk.lock().unwrap();
        held.stamp(
            vec![
                json!({"id": "u1", "at": "2026-01-01T00:00:00Z", "role": "user", "content": "first"}),
                json!({"id": "a1", "at": "2026-01-01T00:00:01Z", "role": "assistant", "content": "answer"}),
            ],
            "2026-01-01T00:00:02Z",
        );
        held.model = Some("Sonnet".into());
        held.options_agent = Some("claude-code".into());
        held.options = serde_json::from_value(json!([{
            "id": "model", "label": "Model", "value": "sonnet",
            "choices": [
                {"value": "sonnet", "label": "Sonnet"},
                {"value": "opus", "label": "Opus"}
            ]
        }]))
        .unwrap();
        held.current_mut().usage = Some(serde_json::from_value(json!({"used": 30, "size": 1000})).unwrap());
        held.cursors = true;
    }
    let first: HistoryPage =
        serde_json::from_value(rpc(&fixture, "silk.history.page", json!({"uid": "acp"}))).unwrap();
    assert_eq!(first.entries.len(), 2);
    assert_eq!(first.entries[0].id, "u1");
    assert_eq!(first.entries[0].at.as_deref(), Some("2026-01-01T00:00:00Z"));

    {
        let mut held = talk.lock().unwrap();
        let mut turns = held.current().turns.clone();
        turns.push(json!({"role": "user", "content": "second"}));
        turns.push(json!({"role": "assistant", "content": "next"}));
        held.stamp(turns, "2026-01-02T00:00:00Z");
    }
    let second: HistoryPage =
        serde_json::from_value(rpc(&fixture, "silk.history.page", json!({"uid": "acp"}))).unwrap();
    assert_eq!(second.entries.len(), 4);
    for (before, after) in first.entries.iter().zip(&second.entries) {
        assert_eq!(
            (&before.id, &before.at),
            (&after.id, &after.at),
            "the second run leaves ids and times stable"
        );
    }
    assert!(second.entries[2..].iter().all(|entry| !entry.id.is_empty() && entry.at.is_some()));

    let listed: RunList =
        serde_json::from_value(rpc(&fixture, "silk.run.list", json!({"uid": "acp"}))).unwrap();
    let row = &listed.runs[0];
    assert_eq!(row.model.as_deref(), Some("Sonnet"));
    assert_eq!(row.context.map(|context| (context.used, context.size)), Some((30, Some(1000))));
    assert_eq!(row.options[0].value, "sonnet");
    for settings in [json!({}), json!({"agent": ""})] {
        let options = rpc(
            &fixture,
            "silk.agent.options",
            json!({"uid": "acp", "kind": "silk.acp_agent", "settings": settings}),
        );
        assert_eq!(options["options"][0]["value"], "sonnet", "the known agent's lists need no launch");
    }
    let different = rpc_error(
        &fixture,
        "silk.agent.options",
        json!({"uid": "acp", "kind": "silk.acp_agent", "settings": {"agent": "claude"}}),
    );
    assert!(
        different.message.contains("no agent"),
        "a different agent is asked, not answered from the old lists"
    );
}
