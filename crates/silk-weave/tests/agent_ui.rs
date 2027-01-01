// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The weave-agent-ui methods round-tripped through `Service::rpc` against a
//! real Silk runtime (OKFGRAPH plan §9.3): an offloaded body's 4 KiB preview
//! and its chunked `blob.get`, decisions, the run queue, and grants.

use std::sync::{Arc, Mutex};

use serde_json::{json, Value as J};
use silk_core::toolbox::Floor;
use silk_core::{Decision, DecisionRequest};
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

fn rpc(fixture: &Fixture, method: &str, params: J) -> J {
    fixture.service.rpc(method, &params).unwrap_or_else(|e| panic!("{method}: {e:?}"))
}

fn rpc_error(fixture: &Fixture, method: &str, params: J) -> RpcError {
    match fixture.service.rpc(method, &params) {
        Ok(answer) => panic!("{method} answered {answer}"),
        Err(error) => error,
    }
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
        reason: "writes a file".into(),
    });

    let list = rpc(&fixture, "silk.decision.list", json!({}));
    let rows = list["decisions"].as_array().unwrap();
    assert_eq!(rows.len(), 1, "{list}");
    assert_eq!(rows[0]["id"], "d1");
    assert_eq!(rows[0]["uid"], "1");
    assert_eq!(rows[0]["tool"], "write_file");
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
