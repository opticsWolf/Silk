// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The plugin as Weave runs it: a child process speaking weave-node 2.0 on its
//! stdio. Handshake, `describe`, `silk.*` RPCs, a detached agent run against a
//! local OpenAI-compatible endpoint (its stream coalesced and byte-exact), and
//! a clean exit on end of input and on `bye`.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use serde_json::{json, Value as J};
use weave_node::wire;

struct Plugin {
    child: Child,
    stdin: Option<ChildStdin>,
    frames: mpsc::Receiver<(J, Vec<u8>)>,
    _root: tempfile::TempDir,
}

impl Plugin {
    fn start() -> Plugin {
        let root = tempfile::tempdir().unwrap();
        let mut child = Command::new(env!("CARGO_BIN_EXE_silk-weave-plugin"))
            .arg("--root")
            .arg(root.path())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .expect("the plugin starts");
        let stdout = child.stdout.take().unwrap();
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            while let Ok(Some(frame)) = wire::read_frame(&mut reader as &mut dyn Read) {
                if tx.send(frame).is_err() {
                    break;
                }
            }
        });
        let stdin = child.stdin.take();
        Plugin { child, stdin, frames: rx, _root: root }
    }

    fn send(&mut self, header: J) {
        let stdin = self.stdin.as_mut().expect("stdin is open");
        wire::write_frame(stdin as &mut dyn Write, &header, &[]).expect("the plugin reads");
    }

    fn next(&self) -> (J, Vec<u8>) {
        self.frames.recv_timeout(Duration::from_secs(60)).expect("a frame within 60 s")
    }

    /// The next frame whose op is *op*, skipping others (logged control calls).
    fn next_op(&self, op: &str) -> (J, Vec<u8>) {
        loop {
            let frame = self.next();
            if frame.0["op"] == op {
                return frame;
            }
        }
    }

    fn rpc(&mut self, id: u64, method: &str, params: J) -> J {
        self.send(json!({"op": "rpc", "id": id, "method": method, "params": params}));
        loop {
            let (frame, _) = self.next_op("rpc_result");
            if frame["id"] == id {
                return frame;
            }
        }
    }

    /// Close stdin and wait for a clean exit.
    fn finish_by_eof(mut self) {
        drop(self.stdin.take());
        self.wait_exit();
    }

    fn wait_exit(&mut self) {
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                assert!(status.success(), "the plugin exited with {status}");
                return;
            }
            assert!(Instant::now() < deadline, "the plugin did not exit");
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}

impl Drop for Plugin {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn handshake_describe_rpc_and_a_clean_exit_on_end_of_input() {
    let mut plugin = Plugin::start();
    let (hello, _) = plugin.next();
    assert_eq!(hello["op"], "hello");
    assert_eq!(hello["revision"], "weave-node 2.0");
    assert_eq!(hello["contracts"]["weave-agent-ui"], "1.0-draft");
    assert!(hello["pid"].as_u64().is_some());

    plugin.send(json!({"op": "describe"}));
    let (declarations, _) = plugin.next_op("declarations");
    let declarations = declarations["declarations"].as_array().unwrap().clone();
    assert!(declarations.len() >= 50, "{} kinds", declarations.len());
    for decl in &declarations {
        assert_eq!(decl["format"], "weave-declaration-2");
        assert_eq!(decl["provider"], "process");
        assert!(decl["state"]["signature"].as_str().unwrap().starts_with("sha256:"));
    }
    assert!(declarations.iter().any(|d| d["kind"] == "silk.agent"));

    let status = plugin.rpc(1, "silk.runtime.status", json!({}));
    assert!(status["result"]["root"].is_string(), "{status}");
    let runs = plugin.rpc(2, "silk.run.list", json!({}));
    assert_eq!(runs["result"], json!({"runs": []}));
    let decisions = plugin.rpc(3, "silk.decision.list", json!({}));
    assert_eq!(decisions["result"], json!({"decisions": []}));
    let missing = plugin.rpc(4, "silk.nonsense", json!({}));
    assert_eq!(missing["error"]["code"], -32601);
    let limit = plugin.rpc(5, "silk.blob.get", json!({"hash": "0".repeat(64), "offset": 0, "len": 300_000}));
    assert_eq!(limit["error"]["code"], -32022);

    plugin.finish_by_eof();
}

#[test]
fn bye_shuts_the_runtime_down_and_exits() {
    let mut plugin = Plugin::start();
    plugin.next_op("hello");
    plugin.send(json!({"op": "bye"}));
    plugin.wait_exit();
}

/// An OpenAI-compatible endpoint that streams *deltas* on every
/// `chat/completions` request.
fn fake_endpoint(deltas: Vec<String>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let deltas = deltas.clone();
            std::thread::spawn(move || {
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut request_line = String::new();
                let _ = reader.read_line(&mut request_line);
                let mut length = 0usize;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                        break;
                    }
                    if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        length = value.trim().parse().unwrap_or(0);
                    }
                }
                let mut body = vec![0u8; length];
                let _ = reader.read_exact(&mut body);
                if !request_line.contains("chat/completions") {
                    let _ = stream.write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 11\r\n\
                          Connection: close\r\n\r\n{\"data\":[]}",
                    );
                    return;
                }
                let mut out = String::from(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n\
                     Connection: close\r\n\r\n",
                );
                for delta in &deltas {
                    let chunk = json!({"id": "c", "object": "chat.completion.chunk",
                        "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": null}]});
                    out.push_str(&format!("data: {chunk}\n\n"));
                }
                let last = json!({"id": "c", "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]});
                out.push_str(&format!("data: {last}\n\ndata: [DONE]\n\n"));
                let _ = stream.write_all(out.as_bytes());
                let _ = stream.flush();
            });
        }
    });
    format!("http://127.0.0.1:{port}")
}

fn text_of(frame: &J, payload: &[u8]) -> Option<String> {
    match wire::read_value(&frame["value"], payload).ok()? {
        weave_node::Value::Text(text) => Some(text),
        _ => None,
    }
}

#[test]
fn a_detached_agent_run_streams_coalesced_and_byte_exact() {
    let deltas: Vec<String> = (0..3000).map(|i| format!("tok{i}·é ")).collect();
    let expected: String = deltas.concat();
    let url = fake_endpoint(deltas);
    let handle = silk_models::ModelHandle::endpoint(silk_models::EndpointSpec::openai(url), "fake");
    let model = serde_json::to_string(&handle).unwrap();

    let mut plugin = Plugin::start();
    plugin.next_op("hello");
    let header = json!({
        "op": "compute",
        "kind": "silk.agent",
        "instance": 1,
        "can_detach": true,
        "inputs": [
            ["model_obj", {"json": model}],
            ["user_prompt", {"text": "Say the thing."}],
        ],
        "params": {},
        "state": null,
    });
    let started = Instant::now();
    plugin.send(header);

    // The compute answers `detached` (perhaps after a set_state), never `result`.
    loop {
        let (frame, _) = plugin.next();
        match frame["op"].as_str().unwrap() {
            "detached" => {
                assert_eq!(frame["instance"], 1);
                break;
            }
            "set_state" | "display" | "stream" | "progress" | "status" => {}
            "error" => panic!("the agent did not detach: {frame}"),
            other => panic!("unexpected {other}: {frame}"),
        }
    }

    // While the run streams, the namespace still answers.
    let runs = plugin.rpc(10, "silk.run.list", json!({"uid": "1"}));
    assert_eq!(runs["result"]["runs"][0]["uid"], "1", "{runs}");

    let mut response = String::new();
    let mut transcript = String::new();
    let mut response_frames = 0usize;
    let outputs = loop {
        let (frame, payload) = plugin.next();
        if frame["op"] == "rpc_result" {
            continue;
        }
        assert_eq!(frame["instance"], 1, "every live frame is tagged: {frame}");
        match frame["op"].as_str().unwrap() {
            "stream" if frame["port"] == "response" => {
                response_frames += 1;
                response.push_str(&text_of(&frame, &payload).expect("text"));
            }
            "stream" if frame["port"] == "transcript" => {
                if let Some(text) = text_of(&frame, &payload) {
                    transcript.push_str(&text);
                }
            }
            "finished" => {
                assert!(frame.get("error").is_none(), "the run failed: {frame}");
                break wire::read_values(&frame["outputs"], &payload).unwrap();
            }
            _ => {}
        }
    };
    let elapsed = started.elapsed().as_secs_f64();
    assert_eq!(response, expected, "the response stream is byte-exact");
    assert_eq!(transcript, expected, "the transcript mirrors the chat text byte for byte");
    let ceiling = (elapsed * 31.0).ceil() as usize + 3;
    assert!(response_frames <= ceiling, "{response_frames} frames in {elapsed:.2}s (ceiling {ceiling})");
    assert!(response_frames < 3000, "3000 deltas were coalesced: {response_frames} frames");
    let answer = outputs.iter().find(|(name, _)| name == "response").map(|(_, v)| v.clone());
    assert_eq!(answer, Some(weave_node::Value::Text(expected.trim().to_string())));

    plugin.finish_by_eof();
}

/// A person writes to an agent that never ran and has a prompt of its own: the
/// agent runs with what the person wrote.
#[test]
fn the_first_message_goes_before_the_agents_own_prompt() {
    let url = fake_endpoint(vec!["Hello.".to_string()]);
    let handle = silk_models::ModelHandle::endpoint(silk_models::EndpointSpec::openai(url), "fake");
    let model = serde_json::to_string(&handle).unwrap();
    let mut plugin = Plugin::start();
    plugin.next_op("hello");
    let sent =
        plugin.rpc(1, "silk.prompt.submit", json!({"uid": "n1", "text": "My question", "mode": "send"}));
    assert!(sent["result"].is_object(), "{sent}");
    assert!(sent["result"]["queued"].is_null(), "the window starts the node: {sent}");
    plugin.send(json!({
        "op": "compute", "kind": "silk.agent", "instance": 1, "can_detach": true, "state": null,
        "inputs": [["model_obj", {"json": model}], ["user_prompt", {"text": "Its own prompt."}]],
        "params": {"$uid": "n1"},
    }));
    loop {
        let (frame, _) = plugin.next();
        assert_ne!(frame["op"], "error", "{frame}");
        if frame["op"] == "finished" {
            assert!(frame.get("error").is_none(), "{frame}");
            break;
        }
    }
    let page = plugin.rpc(2, "silk.history.page", json!({"uid": "n1"})).to_string();
    assert!(page.contains("My question"), "{page}");
    assert!(!page.contains("Its own prompt."), "{page}");
    plugin.finish_by_eof();
}

/// The gate's compute waits for a person, and the answer comes in on the same
/// pipe: a call must not queue behind the compute it would end.
#[test]
fn a_waiting_human_gate_is_answered_by_a_call() {
    let mut plugin = Plugin::start();
    plugin.next_op("hello");
    plugin.send(json!({
        "op": "compute", "kind": "silk.human_gate", "instance": 1, "can_detach": true, "state": null,
        "inputs": [["payload", {"text": "the text"}]], "params": {"$uid": "gate", "timeout_s": 30},
    }));
    let asked = Instant::now();
    let id = loop {
        let open = plugin.rpc(1, "silk.decision.list", json!({}));
        if let Some(id) = open["result"]["decisions"][0]["id"].as_str() {
            break id.to_string();
        }
        assert!(asked.elapsed() < Duration::from_secs(20), "the gate never asked");
        std::thread::sleep(Duration::from_millis(20));
    };
    plugin.send(json!({"op": "rpc", "id": 2, "method": "silk.decision.resolve",
                       "params": {"id": id, "verdict": "allow"}}));
    let (result, _) = plugin.next_op("finished");
    assert!(result.to_string().contains("approved"), "{result}");
    assert!(asked.elapsed() < Duration::from_secs(25), "answered, not timed out");
}

/// The host adds a structure to the declaration, so a port the declaration
/// already has would be there twice.
#[test]
fn a_grown_node_reports_only_its_added_ports() {
    let mut plugin = Plugin::start();
    plugin.next_op("hello");
    for (extra, added) in [(0, json!([])), (1, json!([{"name": "model_1", "type": "model_handle"}]))] {
        plugin.send(json!({"op": "structure", "kind": "silk.model_fallback", "state": null,
                           "facts": {"extra": extra}}));
        let (answer, _) = plugin.next_op("structure_result");
        assert_eq!(answer["structure"], json!({"inputs": added, "outputs": [], "controls": []}));
    }
}

/// The host sends its ordinary requests one at a time, some of them from the
/// window's own thread: a gate that waits must not keep them waiting, and
/// stopping it takes its question back.
#[test]
fn a_waiting_human_gate_does_not_hold_up_other_nodes() {
    let mut plugin = Plugin::start();
    plugin.next_op("hello");
    let started = Instant::now();
    plugin.send(json!({
        "op": "compute", "kind": "silk.human_gate", "instance": 1, "can_detach": true, "state": null,
        "inputs": [["payload", {"text": "the text"}]], "params": {"$uid": "gate", "timeout_s": 60},
    }));
    plugin.next_op("detached");
    plugin.send(json!({"op": "on_finished", "kind": "silk.task", "instance": 2, "state": null,
                       "params": {"$uid": "task"}, "cached": []}));
    plugin.next_op("hook_result");
    while plugin.rpc(1, "silk.decision.list", json!({}))["result"]["decisions"][0].is_null() {
        assert!(started.elapsed() < Duration::from_secs(20), "the gate never asked");
        std::thread::sleep(Duration::from_millis(20));
    }
    plugin.send(json!({"op": "cancel", "instance": 1}));
    let (ended, _) = plugin.next_op("finished");
    assert_eq!(ended["error"]["code"], "cancelled", "{ended}");
    // The gate ends first and takes its question back right after.
    let ended = Instant::now();
    while plugin.rpc(2, "silk.decision.list", json!({}))["result"]["decisions"] != json!([]) {
        assert!(ended.elapsed() < Duration::from_secs(5), "the question is withdrawn");
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(started.elapsed() < Duration::from_secs(30));
}
