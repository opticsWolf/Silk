// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! M-S5's gate: the ACP SDK's own client drives `silk-cli acp` as a
//! process. One session runs a prompt with a permission prompt, then a
//! prompt that is cancelled; a second process loads the session, replays
//! it, and runs on from it with a permission rejected.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use agent_client_protocol::schema::ProtocolVersion;
use agent_client_protocol::v1::schema::{
    CancelNotification, ContentBlock, InitializeRequest, LoadSessionRequest, NewSessionRequest,
    PromptRequest, RequestPermissionOutcome, RequestPermissionRequest, RequestPermissionResponse,
    SelectedPermissionOutcome, SessionNotification, SessionUpdate, StopReason, ToolCallContent,
    ToolCallStatus,
};
use agent_client_protocol::v1::ConnectionTo;
use agent_client_protocol::{AcpAgent, AcpAgentConfig, Agent, Client};
use tokio::sync::mpsc;

const SCRIPT: &str = r#"{"native": true, "replies": [
  {"text": "Writing it.", "calls": [{"id": "c1", "name": "write_file", "args": {"path": "note.txt", "content": "hello\n"}}]},
  {"text": "Done."},
  {"hang": "Thinking about it"}
]}"#;

/// What the client saw and how it answers.
#[derive(Clone)]
struct Rig {
    answer: Arc<Mutex<&'static str>>,
    asked: Arc<Mutex<Vec<RequestPermissionRequest>>>,
}

fn agent(script: &Path) -> AcpAgent {
    AcpAgent::new(AcpAgentConfig::new(PathBuf::from(env!("CARGO_BIN_EXE_silk-cli"))).args([
        "acp",
        "--script",
        &script.to_string_lossy(),
    ]))
}

fn text(u: &SessionUpdate) -> Option<(&'static str, String)> {
    let (who, c) = match u {
        SessionUpdate::UserMessageChunk(c) => ("user", c),
        SessionUpdate::AgentMessageChunk(c) => ("agent", c),
        _ => return None,
    };
    match &c.content {
        ContentBlock::Text(t) => Some((who, t.text.clone())),
        _ => None,
    }
}

/// Run `main` against a fresh `silk-cli acp`, collecting updates.
async fn connect<F, R>(script: &Path, rig: Rig, main: F) -> R
where
    F: AsyncFnOnce(ConnectionTo<Agent>, mpsc::UnboundedReceiver<SessionUpdate>) -> R,
{
    let (tx, rx) = mpsc::unbounded_channel();
    let r2 = rig.clone();
    let mut rx = Some(rx);
    let out = Client
        .v1()
        .on_receive_notification(
            async move |n: SessionNotification, _cx| {
                let _ = tx.send(n.update);
                Ok(())
            },
            agent_client_protocol::on_receive_notification!(),
        )
        .on_receive_request(
            async move |req: RequestPermissionRequest, responder, _cx| {
                let pick = *r2.answer.lock().unwrap();
                r2.asked.lock().unwrap().push(req);
                responder.respond(RequestPermissionResponse::new(RequestPermissionOutcome::Selected(
                    SelectedPermissionOutcome::new(pick),
                )))
            },
            agent_client_protocol::on_receive_request!(),
        )
        .connect_with(agent(script), async move |cx: ConnectionTo<Agent>| {
            let init = cx.send_request(InitializeRequest::new(ProtocolVersion::V1)).block_task().await?;
            assert!(init.agent_capabilities.load_session, "loadSession is offered");
            Ok(main(cx, rx.take().unwrap()).await)
        })
        .await;
    out.expect("the connection")
}

fn drain(rx: &mut mpsc::UnboundedReceiver<SessionUpdate>) -> Vec<SessionUpdate> {
    let mut v = Vec::new();
    while let Ok(u) = rx.try_recv() {
        v.push(u);
    }
    v
}

fn prompt(sid: &str, text: &str) -> PromptRequest {
    PromptRequest::new(sid.to_string(), vec![ContentBlock::from(text.to_string())])
}

fn texts(updates: &[SessionUpdate]) -> Vec<(&'static str, String)> {
    updates.iter().filter_map(text).collect()
}

fn update_of<'a>(
    updates: &'a [SessionUpdate],
    id: &str,
) -> Option<&'a agent_client_protocol::v1::schema::ToolCallUpdate> {
    updates.iter().find_map(|u| match u {
        SessionUpdate::ToolCallUpdate(t) if &*t.tool_call_id.0 == id => Some(t),
        _ => None,
    })
}

#[tokio::test(flavor = "multi_thread")]
async fn a_client_runs_asks_cancels_and_loads() {
    tokio::time::timeout(Duration::from_secs(120), gate()).await.expect("the gate finishes in time");
}

async fn gate() {
    let tmp = tempfile::tempdir().unwrap();
    let script = tmp.path().join("script.json");
    std::fs::write(&script, SCRIPT).unwrap();
    let cwd = tmp.path().join("work");
    std::fs::create_dir_all(&cwd).unwrap();
    let cwd = std::fs::canonicalize(&cwd).unwrap();
    let rig = Rig { answer: Arc::new(Mutex::new("allow_once")), asked: Arc::default() };

    // A session: a prompt with a permission prompt, then a cancel.
    let c = cwd.clone();
    let sid = connect(&script, rig.clone(), async move |cx, mut rx| {
        let sid = cx.send_request(NewSessionRequest::new(c.clone())).block_task().await.unwrap().session_id;
        let sid = sid.0.to_string();

        let done = cx.send_request(prompt(&sid, "write a note")).block_task().await.unwrap();
        assert_eq!(done.stop_reason, StopReason::EndTurn);
        let seen = drain(&mut rx);
        let call = seen.iter().find_map(|u| match u {
            SessionUpdate::ToolCall(t) => Some(t),
            _ => None,
        });
        let call = call.expect("a tool_call update");
        assert_eq!(&*call.tool_call_id.0, "c1");
        assert_eq!(call.status, ToolCallStatus::Pending);
        let end = update_of(&seen, "c1").expect("the call's end");
        assert_eq!(end.fields.status, Some(ToolCallStatus::Completed));
        let diff = end.fields.content.as_ref().unwrap().iter().find_map(|c| match c {
            ToolCallContent::Diff(d) => Some(d),
            _ => None,
        });
        let diff = diff.expect("a diff of the write");
        assert_eq!(diff.new_text, "hello\n");
        assert_eq!(diff.old_text, None, "a new file");
        let said: String = texts(&seen).into_iter().map(|(_, t)| t).collect();
        assert_eq!(said, "Writing it. Done. ");

        // A cancel mid-answer ends the prompt `cancelled`.
        let running = cx.send_request(prompt(&sid, "think")).block_task();
        let cancel = async {
            loop {
                let u = rx.recv().await.expect("updates");
                if text(&u).is_some_and(|(_, t)| t.starts_with("Thinking")) {
                    break;
                }
            }
            cx.send_notification(CancelNotification::new(sid.clone())).unwrap();
        };
        let (ended, ()) = tokio::join!(running, cancel);
        assert_eq!(ended.unwrap().stop_reason, StopReason::Cancelled);
        sid
    })
    .await;

    assert_eq!(std::fs::read_to_string(cwd.join("note.txt")).unwrap(), "hello\n");
    {
        let asked = rig.asked.lock().unwrap();
        assert_eq!(asked.len(), 1, "one permission prompt");
        assert_eq!(&*asked[0].tool_call.tool_call_id.0, "c1");
        let ids: Vec<&str> = asked[0].options.iter().map(|o| &*o.option_id.0).collect();
        assert_eq!(ids, ["allow_once", "allow_run", "allow_always", "reject"]);
    }

    // A second process loads it: the replay, then a run on from it.
    *rig.answer.lock().unwrap() = "reject";
    let c = cwd.clone();
    let id = sid.clone();
    connect(&script, rig.clone(), async move |cx, mut rx| {
        cx.send_request(LoadSessionRequest::new(id.clone(), c.clone())).block_task().await.unwrap();
        let replay = drain(&mut rx);
        let said = texts(&replay);
        assert_eq!(said[0], ("user", "write a note".to_string()), "{said:?}");
        assert_eq!(said[1], ("agent", "Writing it. ".to_string()));
        assert!(said.contains(&("agent", "Done. ".to_string())), "{said:?}");
        assert!(said.contains(&("user", "think".to_string())), "{said:?}");
        let partial = said.iter().any(|(who, t)| *who == "agent" && t.starts_with("Thinking"));
        assert!(partial, "the cancelled answer is kept: {said:?}");
        assert!(replay.iter().any(|u| matches!(u, SessionUpdate::ToolCall(t) if &*t.tool_call_id.0 == "c1")));
        assert_eq!(update_of(&replay, "c1").unwrap().fields.status, Some(ToolCallStatus::Completed));

        let again = cx.send_request(prompt(&id, "overwrite it")).block_task().await.unwrap();
        assert_eq!(again.stop_reason, StopReason::EndTurn);
        let seen = drain(&mut rx);
        assert_eq!(update_of(&seen, "c1").unwrap().fields.status, Some(ToolCallStatus::Failed), "rejected");

        let missing = cx.send_request(LoadSessionRequest::new("nope", c.clone())).block_task().await;
        assert!(missing.is_err(), "an unknown session is refused");
    })
    .await;
    assert_eq!(rig.asked.lock().unwrap().len(), 2);
}
