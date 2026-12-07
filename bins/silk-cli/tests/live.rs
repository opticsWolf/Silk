// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! M-S8's carry-over gate: `silk-cli run` and `silk-cli acp` on a live model
//! (SILK_RUST_PLAN §20).
//!
//! A scripted client cannot catch a wire bug, so these tests start a real
//! HTTP server on `127.0.0.1:0` that speaks the OpenAI chat API (SSE, tool
//! calls, `[DONE]`) and drive the built binary against it. What is being
//! checked is the whole path a person runs: `--model`/`--base-url` and
//! `acp.toml` → `silk-models`' client → `GraphEngine` → the loop and its
//! tools → the terminal, and the runtime's teardown on the way out.
//!
//! Each child gets `USERPROFILE`/`HOME` pointed at the test's temporary
//! directory, so the runtime's `~/.weave/silk` (`runs/`, `grants.json`,
//! `secrets.json`) is the test's and not the machine's.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use agent_client_protocol::schema::ProtocolVersion;
use agent_client_protocol::v1::schema::{
    ContentBlock, InitializeRequest, NewSessionRequest, PromptRequest, SessionNotification, SessionUpdate,
    StopReason,
};
use agent_client_protocol::{AcpAgent, AcpAgentConfig, Client};
use serde_json::{json, Value as J};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc;

/// The model name every test's mock server answers to.
const MODEL: &str = "mock-model";

/// One request the mock server answered.
struct Record {
    route: String,
    body: J,
    authorization: Option<String>,
}

impl Record {
    fn is_chat(&self) -> bool {
        self.route.split('?').next() == Some("/v1/chat/completions")
    }
}

/// What a server was asked: route, body, and the `Authorization` it read.
type Recording = Arc<Mutex<Vec<(String, J, Option<String>)>>>;

struct Mock {
    base_url: String,
    seen: Recording,
    task: tokio::task::JoinHandle<()>,
}

impl Drop for Mock {
    fn drop(&mut self) {
        self.task.abort();
    }
}

impl Mock {
    async fn start() -> Mock {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
        let port = listener.local_addr().expect("the port").port();
        let seen: Recording = Arc::new(Mutex::new(Vec::new()));
        let recorded = seen.clone();
        let task = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else { return };
                let recorded = recorded.clone();
                tokio::spawn(async move {
                    let _ = serve(stream, recorded).await;
                });
            }
        });
        Mock { base_url: format!("http://127.0.0.1:{port}/v1"), seen, task }
    }

    fn url(&self) -> &str {
        &self.base_url
    }

    /// Every request seen, in order. `GraphEngine` also asks `/tokenize` for
    /// its prompt count, so a test filters to the route it is about.
    fn records(&self) -> Vec<Record> {
        let seen = self.seen.lock().expect("the recording");
        seen.iter()
            .map(|(route, body, authorization)| Record {
                route: route.clone(),
                body: body.clone(),
                authorization: authorization.clone(),
            })
            .collect()
    }

    /// The chat requests: what the model was actually asked.
    fn chats(&self) -> Vec<Record> {
        self.records().into_iter().filter(Record::is_chat).collect()
    }
}

async fn serve(mut stream: TcpStream, seen: Recording) -> std::io::Result<()> {
    let mut buffer = Vec::new();
    let mut chunk = [0u8; 8192];
    // The head, then exactly Content-Length bytes of body.
    let body_start = loop {
        let n = stream.read(&mut chunk).await?;
        if n == 0 {
            return Ok(());
        }
        buffer.extend_from_slice(&chunk[..n]);
        if let Some(position) = find(&buffer, b"\r\n\r\n") {
            break position + 4;
        }
    };
    let head = String::from_utf8_lossy(&buffer[..body_start]).to_string();
    let mut lines = head.lines();
    let request_line = lines.next().unwrap_or("").to_string();
    let mut length = 0usize;
    let mut authorization = None;
    for line in lines {
        let Some((name, value)) = line.split_once(':') else { continue };
        if name.eq_ignore_ascii_case("content-length") {
            length = value.trim().parse().unwrap_or(0);
        } else if name.eq_ignore_ascii_case("authorization") {
            authorization = Some(value.trim().to_string());
        }
    }
    while buffer.len() < body_start + length {
        let n = stream.read(&mut chunk).await?;
        if n == 0 {
            break;
        }
        buffer.extend_from_slice(&chunk[..n]);
    }
    let body_text = String::from_utf8_lossy(&buffer[body_start..]).to_string();
    let body: J = serde_json::from_str(&body_text).unwrap_or(J::Null);
    let route = request_line.split_whitespace().nth(1).unwrap_or("/").to_string();
    seen.lock().expect("the recording").push((route.clone(), body.clone(), authorization));
    match route.split('?').next().unwrap_or("/") {
        "/v1/chat/completions" => chat(&mut stream, &body).await,
        _ => write_json(&mut stream, 404, &json!({"error": {"message": "no such route"}})).await,
    }
}

/// The answers, by what was asked: a note is written first and confirmed
/// after its tool result; anything else is a plain answer. One server is
/// every case.
async fn chat(stream: &mut TcpStream, body: &J) -> std::io::Result<()> {
    let messages = body.get("messages").and_then(J::as_array).cloned().unwrap_or_default();
    let asked = messages
        .iter()
        .rev()
        .find(|m| m["role"] == "user")
        .and_then(|m| m["content"].as_str())
        .unwrap_or("")
        .to_lowercase();
    let saw_tool_result = messages.iter().any(|m| m["role"] == "tool");

    let frames: Vec<String> = if asked.contains("write a note") && !saw_tool_result {
        vec![
            sse(json!({"choices": [{"delta": {"tool_calls": [{
                "index": 0, "id": "call_1",
                "function": {"name": "write_file", "arguments": "{\"path\": \"note.txt\", \"content\": \"hello\\n\"}"}
            }]}}]})),
            sse(json!({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]})),
            "data: [DONE]\n\n".to_string(),
        ]
    } else if asked.contains("write a note") {
        vec![
            sse(json!({"choices": [{"delta": {"content": "Done."}}]})),
            sse(json!({"choices": [{"delta": {}, "finish_reason": "stop"}],
                       "usage": {"prompt_tokens": 9, "completion_tokens": 1}})),
            "data: [DONE]\n\n".to_string(),
        ]
    } else {
        vec![
            sse(json!({"choices": [{"delta": {"content": "Hello"}}]})),
            sse(json!({"choices": [{"delta": {"content": " there"}}]})),
            sse(json!({"choices": [{"delta": {}, "finish_reason": "stop"}],
                       "usage": {"prompt_tokens": 5, "completion_tokens": 2}})),
            "data: [DONE]\n\n".to_string(),
        ]
    };

    let payload = frames.concat();
    let head = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n\
Content-Length: {}\r\n\r\n",
        payload.len()
    );
    stream.write_all(head.as_bytes()).await?;
    stream.write_all(payload.as_bytes()).await?;
    stream.flush().await
}

fn sse(value: J) -> String {
    format!("data: {value}\n\n")
}

async fn write_json(stream: &mut TcpStream, status: u16, value: &J) -> std::io::Result<()> {
    let body = value.to_string();
    let reason = if status == 200 { "OK" } else { "Not Found" };
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes()).await?;
    stream.write_all(body.as_bytes()).await?;
    stream.flush().await
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|window| window == needle)
}

/// `silk-cli`, with the runtime's home pointed at *home*.
fn silk_cli(home: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_silk-cli"));
    command.env("USERPROFILE", home).env("HOME", home);
    command
}

/// The child's output, with a bound: a wedged run is a failing test, not a
/// hung suite.
async fn output(mut command: Command) -> Output {
    let collected = tokio::task::spawn_blocking(move || command.output());
    let out = tokio::time::timeout(Duration::from_secs(120), collected)
        .await
        .expect("the command finishes in time")
        .expect("the command runs");
    out.expect("the command's output")
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).to_string()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_live_run_streams_the_answer_and_calls_a_tool() {
    let mock = Mock::start().await;
    let tmp = tempfile::tempdir().unwrap();
    let work = tmp.path().join("work");
    std::fs::create_dir_all(&work).unwrap();

    let mut command = silk_cli(tmp.path());
    command.args([
        "run",
        "--model",
        "custom:mock-model",
        "--base-url",
        mock.url(),
        "--cwd",
        work.to_str().unwrap(),
        "--yes",
        "write a note",
    ]);
    let out = output(command).await;
    let (stdout, stderr) = (text(&out.stdout), text(&out.stderr));
    assert_eq!(out.status.code(), Some(0), "stdout: {stdout}\nstderr: {stderr}");

    // The answer streams, the tool call and its result are reported, and the
    // file is there.
    assert!(stdout.contains("Done."), "stdout: {stdout}");
    assert!(stderr.contains("→ write_file"), "stderr: {stderr}");
    assert!(stderr.contains("← write_file ok"), "stderr: {stderr}");
    assert_eq!(std::fs::read_to_string(work.join("note.txt")).unwrap(), "hello\n");
    // §4.1: nothing was left behind on the way out, so no report is printed.
    assert!(!stderr.contains("shutdown"), "the teardown was clean: {stderr}");
    assert!(!stderr.contains("error:"), "no run errors: {stderr}");

    // The wire: two requests, the bare model id, native tools, and the tool's
    // result sent back as a `tool` turn.
    let chats = mock.chats();
    assert_eq!(chats.len(), 2, "{:?}", mock.records().iter().map(|r| &r.route).collect::<Vec<_>>());
    assert_eq!(chats[0].body["model"], MODEL);
    assert_eq!(chats[0].body["stream"], true);
    let tools = chats[0].body["tools"].as_array().expect("a native tools list");
    assert!(tools.iter().any(|t| t["function"]["name"] == "write_file"), "write_file is offered");
    let second = chats[1].body["messages"].as_array().expect("the second request's messages");
    assert!(second.iter().any(|m| m["role"] == "tool"), "the tool's result went back");
    assert_eq!(second[0]["role"], "user", "no system prompt was asked for");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_config_file_carries_the_model_the_system_prompt_and_the_generation_parameters() {
    let mock = Mock::start().await;
    let tmp = tempfile::tempdir().unwrap();
    let work = tmp.path().join("work");
    std::fs::create_dir_all(&work).unwrap();
    let config = tmp.path().join("acp.toml");
    std::fs::write(
        &config,
        format!(
            "[model]\nprovider = \"custom\"\nmodel = \"{MODEL}\"\nbase_url = \"{}\"\n\
temperature = 0.3\nmax_tokens = 64\nsystem_prompt = \"Be brief.\"\n\n\
[agent]\nmax_rounds = 4\n",
            mock.url()
        ),
    )
    .unwrap();

    let mut command = silk_cli(tmp.path());
    command.args(["run", "--config", config.to_str().unwrap(), "--cwd", work.to_str().unwrap(), "say hello"]);
    let out = output(command).await;
    let (stdout, stderr) = (text(&out.stdout), text(&out.stderr));
    assert_eq!(out.status.code(), Some(0), "stdout: {stdout}\nstderr: {stderr}");
    assert!(stdout.contains("Hello there"), "stdout: {stdout}");

    let body = mock.chats().remove(0).body;
    assert_eq!(body["model"], MODEL, "the file's model, on the wire");
    assert_eq!(body["temperature"], json!(0.3));
    assert_eq!(body["max_tokens"], json!(64));
    assert_eq!(body["messages"][0]["role"], "system");
    assert_eq!(body["messages"][0]["content"], "Be brief.");
    assert_eq!(body["messages"][1]["content"], "say hello");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_key_named_on_the_command_line_is_the_bearer_the_endpoint_sees() {
    let mock = Mock::start().await;
    let tmp = tempfile::tempdir().unwrap();
    let work = tmp.path().join("work");
    std::fs::create_dir_all(&work).unwrap();

    let mut command = silk_cli(tmp.path());
    command.env("SILK_CLI_TEST_KEY", "sk-from-the-environment").args([
        "run",
        "--model",
        "custom:mock-model",
        "--base-url",
        mock.url(),
        "--api-key-env",
        "SILK_CLI_TEST_KEY",
        "--cwd",
        work.to_str().unwrap(),
        "say hello",
    ]);
    let out = output(command).await;
    assert_eq!(out.status.code(), Some(0), "stderr: {}", text(&out.stderr));
    let seen = mock.records();
    assert!(!seen.is_empty(), "the endpoint was asked");
    for record in seen {
        assert_eq!(
            record.authorization.as_deref(),
            Some("Bearer sk-from-the-environment"),
            "{} carried the named key",
            record.route
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_missing_key_stops_the_run_before_it_reaches_the_endpoint() {
    let mock = Mock::start().await;
    let tmp = tempfile::tempdir().unwrap();
    let work = tmp.path().join("work");
    std::fs::create_dir_all(&work).unwrap();

    let mut command = silk_cli(tmp.path());
    command.args([
        "run",
        "--model",
        "custom:mock-model",
        "--base-url",
        mock.url(),
        "--api-key-env",
        "SILK_CLI_SURELY_UNSET_KEY",
        "--cwd",
        work.to_str().unwrap(),
        "say hello",
    ]);
    let out = output(command).await;
    let stderr = text(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "stderr: {stderr}");
    assert!(stderr.contains("SILK_CLI_SURELY_UNSET_KEY"), "{stderr}");
    assert!(stderr.contains("secrets.json"), "the message says where a key goes: {stderr}");
    assert!(mock.records().is_empty(), "nothing was asked");
}

#[tokio::test(flavor = "multi_thread")]
async fn the_acp_toml_beside_the_runtime_is_the_last_resort() {
    let mock = Mock::start().await;
    let tmp = tempfile::tempdir().unwrap();
    let work = tmp.path().join("work");
    std::fs::create_dir_all(&work).unwrap();
    // `~/.weave/silk/acp.toml` as this child sees its home.
    let home = tmp.path().join(".weave").join("silk");
    std::fs::create_dir_all(&home).unwrap();
    std::fs::write(
        home.join("acp.toml"),
        format!(
            "[model]
provider = \"custom\"
model = \"{MODEL}\"
base_url = \"{}\"
",
            mock.url()
        ),
    )
    .unwrap();

    let mut command = silk_cli(tmp.path());
    command.args(["run", "--cwd", work.to_str().unwrap(), "say hello"]);
    let out = output(command).await;
    let (stdout, stderr) = (text(&out.stdout), text(&out.stderr));
    assert_eq!(
        out.status.code(),
        Some(0),
        "stdout: {stdout}
stderr: {stderr}"
    );
    assert!(stdout.contains("Hello there"), "stdout: {stdout}");
    assert_eq!(mock.chats().remove(0).body["model"], MODEL);
}

#[tokio::test(flavor = "multi_thread")]
async fn acp_serves_a_live_model_over_the_protocol() {
    let mock = Mock::start().await;
    let tmp = tempfile::tempdir().unwrap();
    let cwd = tmp.path().join("work");
    std::fs::create_dir_all(&cwd).unwrap();
    let cwd = std::fs::canonicalize(&cwd).unwrap();

    let agent = AcpAgent::new(
        AcpAgentConfig::new(PathBuf::from(env!("CARGO_BIN_EXE_silk-cli")))
            .args(["acp", "--model", "custom:mock-model", "--base-url", mock.url()])
            .env("USERPROFILE", tmp.path().to_string_lossy())
            .env("HOME", tmp.path().to_string_lossy()),
    );
    let (tx, mut rx) = mpsc::unbounded_channel();
    let session = cwd.clone();
    let reason = Client
        .v1()
        .on_receive_notification(
            async move |n: SessionNotification, _cx| {
                let _ = tx.send(n.update);
                Ok(())
            },
            agent_client_protocol::on_receive_notification!(),
        )
        .connect_with(agent, async move |cx| {
            cx.send_request(InitializeRequest::new(ProtocolVersion::V1)).block_task().await?;
            let session = cx.send_request(NewSessionRequest::new(session)).block_task().await?;
            let prompt = PromptRequest::new(
                session.session_id.0.to_string(),
                vec![ContentBlock::from("say hello".to_string())],
            );
            let done = cx.send_request(prompt).block_task().await?;
            Ok(done.stop_reason)
        })
        .await
        .expect("the connection");
    assert_eq!(reason, StopReason::EndTurn);

    let mut said = String::new();
    while let Ok(update) = rx.try_recv() {
        if let SessionUpdate::AgentMessageChunk(chunk) = update {
            if let ContentBlock::Text(t) = chunk.content {
                said.push_str(&t.text);
            }
        }
    }
    assert_eq!(said, "Hello there");
    let body = mock.chats().remove(0).body;
    assert_eq!(body["model"], MODEL, "the ACP session's request, on the wire");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_config_that_names_no_model_stops_the_command() {
    let tmp = tempfile::tempdir().unwrap();
    let config = tmp.path().join("acp.toml");
    std::fs::write(&config, "[model]\nprovider = \"openai\"\n").unwrap();

    let mut command = silk_cli(tmp.path());
    command.args(["acp", "--config", config.to_str().unwrap()]);
    let out = output(command).await;
    let stderr = text(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "acp refused the file: {stderr}");
    assert!(stderr.contains("acp.toml"), "{stderr}");
    assert!(stderr.contains("missing field"), "{stderr}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_scripted_run_is_unchanged_by_the_live_path() {
    let tmp = tempfile::tempdir().unwrap();
    let work = tmp.path().join("work");
    std::fs::create_dir_all(&work).unwrap();
    let script = tmp.path().join("answers.json");
    std::fs::write(
        &script,
        r#"{"native": true, "replies": [
  {"text": "Writing it.", "calls": [{"id": "c1", "name": "write_file", "args": {"path": "note.txt", "content": "hi"}}]},
  {"text": "Done."}
]}"#,
    )
    .unwrap();

    let mut command = silk_cli(tmp.path());
    command.args([
        "run",
        "--script",
        script.to_str().unwrap(),
        "--cwd",
        work.to_str().unwrap(),
        "--yes",
        "write a note",
    ]);
    let out = output(command).await;
    let (stdout, stderr) = (text(&out.stdout), text(&out.stderr));
    assert_eq!(out.status.code(), Some(0), "stdout: {stdout}\nstderr: {stderr}");
    assert!(stdout.contains("Writing it.") && stdout.contains("Done."), "stdout: {stdout}");
    assert!(stderr.contains("→ write_file"), "stderr: {stderr}");
    assert_eq!(std::fs::read_to_string(work.join("note.txt")).unwrap(), "hi");
}
