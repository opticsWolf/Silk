// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The M-S6 gate against a **real** `llama-server` (§20).
//!
//! Every test here is `#[ignore]`: they start a process, load weights and
//! take seconds to minutes, so they are run deliberately, not on every
//! `cargo test`. Nothing is hard-coded; the environment says where things
//! are:
//!
//! ```text
//! SILK_LLAMA_SERVER      path to llama-server (or its directory)
//! SILK_TEST_GGUF         a chat/instruct GGUF
//! SILK_TEST_EMBED_GGUF   an embedding GGUF (defaults to SILK_TEST_GGUF)
//! SILK_TEST_RERANK_GGUF  a Qwen3 instruct GGUF for logprob ranking
//!                        (defaults to SILK_TEST_GGUF)
//! SILK_TEST_LLAMA_URL    an already-running server, e.g. http://127.0.0.1:8080
//! SILK_TEST_TIMEOUT_SECS how long a load may take (default 300)
//! ```
//!
//! A test whose environment is missing prints what it needed and returns;
//! it does not fail, because "this machine has no GGUF" is not a bug in the
//! crate. A test whose environment is set fails when its server will not
//! start: a gate that was asked to run must not pass by skipping. Everything a test starts, it stops — including on panic, through
//! [`GateServer`]'s `Drop`.
//!
//! Run them with:
//!
//! ```text
//! cargo test -p silk-models --test llama_gate -- --ignored --nocapture --test-threads=1
//! ```

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures::StreamExt;
use serde_json::json;
use silk_core::{AgentLoop, RetryPolicy, RunEvent, RunInput, RunOutcome, ToolBox};
use silk_models::client::{ChatClient, ChatRequest, ModelDelta, WireMessage};
use silk_models::llama_pool::{find_free_port, LlamaSpec, MIN_BUILD};
use silk_models::openai::llama_capabilities;
use silk_models::{GraphEngine, OpenAiCompat, ResolvedModel};
use silk_sandbox::process::{self, Child, SpawnPolicy};

// -- environment ------------------------------------------------------------

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.trim().is_empty())
}

fn env_path(name: &str) -> Option<PathBuf> {
    env(name).map(PathBuf::from)
}

fn timeout() -> Duration {
    Duration::from_secs(env("SILK_TEST_TIMEOUT_SECS").and_then(|v| v.parse().ok()).unwrap_or(300))
}

/// The binary, from `SILK_LLAMA_SERVER` (a file or the directory holding it)
/// or from the crate's own search.
fn binary() -> Option<PathBuf> {
    if let Some(path) = env_path("SILK_LLAMA_SERVER") {
        if path.is_dir() {
            for name in ["llama-server.exe", "llama-server"] {
                let candidate = path.join(name);
                if candidate.exists() {
                    return Some(candidate);
                }
            }
            return None;
        }
        if path.exists() {
            return Some(path);
        }
        return None;
    }
    silk_models::llama_pool::find_llama_server()
}

fn skip(what: &str, needed: &[&str]) {
    eprintln!("skipped {what}: set {} to run this gate", needed.join(", "));
}

// -- a server started by the test -------------------------------------------

/// A llama-server the test owns. Killed on drop, never adopted.
struct GateServer {
    /// The server's own process tree: dropping the handle kills it.
    child: Option<Child>,
    base: String,
    model: String,
    log: PathBuf,
}

impl Drop for GateServer {
    fn drop(&mut self) {
        if let Some(child) = self.child.as_mut() {
            let _ = child.start_kill();
        }
    }
}

/// The server command, built on demand: a guarded spawn may build it twice.
fn gate_command(binary: &Path, spec: &LlamaSpec, port: u16, log: &Path) -> tokio::process::Command {
    let mut command = tokio::process::Command::new(binary);
    command.args(spec.args(port)).stdin(Stdio::null()).stdout(Stdio::null());
    match std::fs::File::create(log) {
        Ok(file) => command.stderr(Stdio::from(file)),
        Err(_) => command.stderr(Stdio::null()),
    };
    // The backend needs its sibling DLLs, so it runs from its own directory
    // (Windows loader rule, not ours).
    if let Some(parent) = binary.parent() {
        command.current_dir(parent);
    }
    process::no_console(&mut command);
    command
}

impl GateServer {
    /// Start a server for `spec` and wait for `/health`.
    async fn start(spec: &LlamaSpec) -> Result<GateServer, String> {
        let port =
            if spec.port != 0 { spec.port } else { find_free_port().await.map_err(|e| e.to_string())? };
        let binary = spec
            .binary
            .clone()
            .or_else(binary)
            .ok_or_else(|| "no llama-server binary: set SILK_LLAMA_SERVER".to_string())?;
        let log = std::env::temp_dir().join(format!("silk-gate-{}-{port}.log", std::process::id()));
        std::fs::File::create(&log).map_err(|e| format!("{}: {e}", log.display()))?;
        // The same guarded spawn every Silk child gets: a gate that leaks a
        // `llama-server` keeps the card and the port for the next run.
        let child = process::spawn(
            SpawnPolicy::FailClosed,
            || gate_command(&binary, spec, port, &log),
            "llama-server",
        )
        .map_err(|e| format!("{}: {e}", binary.display()))?;
        let base = format!("http://127.0.0.1:{port}");
        let mut server = GateServer {
            child: Some(child),
            base,
            model: spec.model_path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default(),
            log,
        };
        if !server.wait_ready().await {
            let tail = std::fs::read_to_string(&server.log).unwrap_or_default();
            let tail: String = tail
                .lines()
                .rev()
                .take(20)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect::<Vec<_>>()
                .join("\n");
            return Err(format!("the server did not become ready; log tail:\n{tail}"));
        }
        Ok(server)
    }

    fn client(&self) -> OpenAiCompat {
        OpenAiCompat::local(reqwest::Client::new(), format!("{}/v1", self.base), &self.model)
            .with_capabilities(llama_capabilities(Some(8192)))
    }

    async fn wait_ready(&mut self) -> bool {
        let client = self.client();
        let deadline = Instant::now() + timeout();
        while Instant::now() < deadline {
            if let Some(child) = self.child.as_mut() {
                if let Ok(Some(status)) = child.try_wait() {
                    let tail = std::fs::read_to_string(&self.log).unwrap_or_default();
                    eprintln!("the server exited early ({status}):\n{tail}");
                    return false;
                }
            }
            if client.health().await {
                // `/health` answers before the model is seated on some
                // builds; `/props` only answers once it is.
                if let Ok(props) = client.props().await {
                    if props.get("default_generation_settings").is_some()
                        || props.get("total_slots").is_some()
                        || props.get("model_path").is_some()
                    {
                        return true;
                    }
                }
            }
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
        false
    }
}

/// A server for a chat-shaped gate: an external URL if one is given,
/// otherwise a server started from `SILK_TEST_GGUF`.
async fn chat_server() -> Option<GateServer> {
    if let Some(url) = env("SILK_TEST_LLAMA_URL") {
        let base = url.trim_end_matches('/').to_string();
        let http = reqwest::Client::new();
        let spec = silk_models::EndpointSpec::openai(&base);
        match silk_models::endpoint::connect(
            &http,
            &spec,
            "",
            &silk_core::secrets::Secrets::environment_only(),
            Duration::from_secs(5),
        )
        .await
        {
            Ok(connected) => {
                return Some(GateServer { child: None, base, model: connected.model, log: PathBuf::new() })
            }
            Err(error) => panic!("SILK_TEST_LLAMA_URL is set but unusable: {error}"),
        }
    }
    let (Some(binary), Some(gguf)) = (binary(), env_path("SILK_TEST_GGUF")) else {
        skip("a chat gate", &["SILK_LLAMA_SERVER", "SILK_TEST_GGUF"]);
        return None;
    };
    let spec = LlamaSpec::new(&gguf).with_binary(binary).with_context(4096).with_slots(1);
    Some(start_or_fail(&spec, "chat").await)
}

/// Start a server the environment asked for, or fail the gate.
async fn start_or_fail(spec: &LlamaSpec, what: &str) -> GateServer {
    match GateServer::start(spec).await {
        Ok(server) => server,
        Err(error) => panic!("the {what} server would not start: {error}"),
    }
}

fn user(text: &str) -> Vec<WireMessage> {
    vec![WireMessage::new("user", text)]
}

async fn report_version(binary: &Path) {
    let version = silk_models::llama_pool::probe_version(binary).await;
    println!(
        "llama-server: build {:?}, backend {}; /v1/systemone needs build {} or newer ({})",
        version.build,
        version.backend,
        MIN_BUILD,
        if version.has_systemone() { "available" } else { "absent" }
    );
}

// -- chat -------------------------------------------------------------------

#[tokio::test]
#[ignore = "real llama-server: set SILK_LLAMA_SERVER and SILK_TEST_GGUF"]
async fn gate_chat_streams_text() {
    let Some(server) = chat_server().await else { return };
    let client = server.client();
    let mut stream = client.stream(
        ChatRequest {
            messages: user("Name one colour. Answer with the word only."),
            gen: [("temperature".to_string(), json!(0.0))].into_iter().collect(),
            ..Default::default()
        },
        silk_core::CancelToken::new(),
    );
    let mut streamed = String::new();
    let mut finished = None;
    while let Some(delta) = stream.next().await {
        match delta {
            Ok(ModelDelta::Text(text)) => streamed.push_str(&text),
            Ok(ModelDelta::Done { finish_reason }) => finished = finish_reason,
            Ok(_) => {}
            Err(error) => panic!("chat failed: {}", error.0),
        }
    }
    println!("the raw stream said {streamed:?} (finish: {finished:?})");
    assert!(!streamed.trim().is_empty(), "the raw stream produced no text");
    // The stream above is consumed for its deltas; ask once more for text
    // through the engine, which is what Silk actually uses.
    let engine = GraphEngine::new(vec![ResolvedModel::new(Arc::new(client.clone()))])
        .with_system("Answer in one short sentence.");
    let mut run = AgentLoop::new(Box::new(engine));
    let mut events: Vec<RunEvent> = Vec::new();
    let outcome = run.run(RunInput::text("Say hello."), &mut events).await;
    assert!(matches!(outcome, RunOutcome::Final { .. }), "{outcome:?}");
    let text = outcome.text().trim().to_string();
    println!("chat said: {text:?} (first stream finished: {finished:?})");
    assert!(!text.is_empty(), "the model said nothing");
}

#[tokio::test]
#[ignore = "real llama-server: set SILK_LLAMA_SERVER and SILK_TEST_GGUF"]
async fn gate_tools_are_called_natively() {
    let Some(server) = chat_server().await else { return };
    let client = server.client();
    assert_eq!(
        client.capabilities().tools,
        silk_models::ToolSupport::Native,
        "the pool's client must advertise native tools"
    );
    let engine = GraphEngine::new(vec![ResolvedModel::new(Arc::new(client))]);
    let mut toolbox = ToolBox::new();
    toolbox.add(Arc::new(silk_core::FnTool::new(
        "get_time",
        "the current time in a city",
        json!({"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}),
        |args, _ctx| async move {
            Ok(format!("12:00 in {}", args.get("city").and_then(|c| c.as_str()).unwrap_or("?")))
        },
    )));
    let mut run = AgentLoop::new(Box::new(engine)).tools(Arc::new(toolbox)).max_rounds(3);
    let mut events: Vec<RunEvent> = Vec::new();
    let outcome =
        run.run(RunInput::text("What time is it in Lisbon? Use the get_time tool."), &mut events).await;
    let kinds: Vec<&str> = events.iter().map(|e| e.kind()).collect();
    println!("tool gate events: {kinds:?}");
    assert!(kinds.contains(&"tool.call"), "the model called no tool: {outcome:?}");
    assert!(matches!(outcome, RunOutcome::Final { .. }), "{outcome:?}");
}

// -- embeddings, rerank, tokenize, systemone --------------------------------

#[tokio::test]
#[ignore = "real llama-server: set SILK_TEST_EMBED_GGUF"]
async fn gate_embeddings() {
    let Some(gguf) = env_path("SILK_TEST_EMBED_GGUF").or_else(|| env_path("SILK_TEST_GGUF")) else {
        skip("the embeddings gate", &["SILK_TEST_EMBED_GGUF"]);
        return;
    };
    let Some(binary) = binary() else {
        skip("the embeddings gate", &["SILK_LLAMA_SERVER"]);
        return;
    };
    report_version(&binary).await;
    let spec = LlamaSpec::new(&gguf).with_binary(binary).with_context(2048).embedding(true);
    let server = start_or_fail(&spec, "embedding").await;
    let vectors = server
        .client()
        .embed(&["a silk thread".to_string(), "a silk worm".to_string()])
        .await
        .expect("embeddings failed");
    assert_eq!(vectors.len(), 2);
    assert!(!vectors[0].is_empty());
    assert_eq!(vectors[0].len(), vectors[1].len());
    let dot: f32 = vectors[0].iter().zip(&vectors[1]).map(|(a, b)| a * b).sum();
    println!("embedding dim {}, dot {dot:.4}", vectors[0].len());
    assert!(dot.is_finite());
}

#[tokio::test]
#[ignore = "real llama-server: set SILK_TEST_RERANK_GGUF (a Qwen3 instruct GGUF)"]
async fn gate_rerank_with_qwen3_logprobs() {
    let Some(gguf) = env_path("SILK_TEST_RERANK_GGUF").or_else(|| env_path("SILK_TEST_GGUF")) else {
        skip("the rerank gate", &["SILK_TEST_RERANK_GGUF"]);
        return;
    };
    let Some(binary) = binary() else {
        skip("the rerank gate", &["SILK_LLAMA_SERVER"]);
        return;
    };
    let spec = LlamaSpec::new(&gguf).with_binary(binary).with_context(4096);
    let server = start_or_fail(&spec, "rerank").await;
    let client = server.client();
    let query = "how do I weave silk?";
    let documents = vec![
        "Silk is woven on a loom from reeled filaments.".to_string(),
        "Bananas are a good source of potassium.".to_string(),
    ];
    let scores = client.rerank_logprob(query, &documents).await.expect("logprob rerank failed");
    assert_eq!(scores.len(), 2);
    println!("logprob scores: {scores:?}");
    assert!(scores[0].score > scores[1].score, "the relevant document must win: {scores:?}");
    // The server's own rerank route, when the build has it.
    match client.rerank(query, &documents).await {
        Ok(route_scores) => {
            println!("server rerank: {route_scores:?}");
            assert_eq!(route_scores.len(), 2);
        }
        Err(error) => println!("the server has no rerank route ({}), logprobs only", error.message()),
    }
}

#[tokio::test]
#[ignore = "real llama-server: set SILK_LLAMA_SERVER and SILK_TEST_GGUF"]
async fn gate_tokenize_is_the_servers_own() {
    let Some(server) = chat_server().await else { return };
    let client = server.client();
    let tokens = client.tokenize_exact("hello world").await.expect("tokenize failed");
    println!("tokens: {tokens:?}");
    assert!(!tokens.is_empty());
    let estimated = silk_models::estimate_tokens("hello world");
    assert!((tokens.len() as i64 - estimated as i64).abs() <= 3, "{} vs {estimated}", tokens.len());
    assert!(client.tokenize("hello world").await.unwrap_or(0) > 0);
}

#[tokio::test]
#[ignore = "real llama-server b11361+: set SILK_LLAMA_SERVER and SILK_TEST_GGUF"]
async fn gate_systemone_answers_typed_questions() {
    let Some(server) = chat_server().await else { return };
    let client = server.client();
    let questions = json!({
        "fine": {"type": "noul", "instructions": "is the request something a silk weaver would ask?"},
        "team": {"type": "choice", "instructions": "which team owns it?",
                 "criteria": {"weaving": "looms and thread", "shipping": null}}
    });
    match client.systemone(&json!("where do I buy a loom?"), &questions).await {
        Ok(response) => {
            println!("systemone: {:?}", response.answers);
            assert!(response.answers.get("fine").is_some(), "{:?}", response.answers);
        }
        Err(error) => {
            // 404: a build older than MIN_BUILD has no route. 501: the route
            // exists and says this model is not a decision model. Anything
            // else is a failure of the client or the server.
            println!("systemone refused: {}", error.message());
            assert!(matches!(error.status, Some(404) | Some(501)), "unexpected failure: {error:?}");
        }
    }
}

// -- kill mid-stream --------------------------------------------------------

#[tokio::test]
#[ignore = "real llama-server: set SILK_LLAMA_SERVER and SILK_TEST_GGUF"]
async fn gate_kill_mid_stream_is_transient_and_retried() {
    let (Some(binary), Some(gguf)) = (binary(), env_path("SILK_TEST_GGUF")) else {
        skip("the kill-mid-stream gate", &["SILK_LLAMA_SERVER", "SILK_TEST_GGUF"]);
        return;
    };
    let spec = LlamaSpec::new(&gguf).with_binary(&binary).with_context(4096);
    let mut server = start_or_fail(&spec, "kill-gate").await;
    let client = server.client();

    // A long answer, killed while it streams: after its first text, or after
    // a few seconds if a thinking model has streamed no answer text yet.
    let mut stream = client.stream(
        ChatRequest {
            messages: user("Count from 1 to 400, one number per line."),
            gen: [("temperature".to_string(), json!(0.0)), ("max_tokens".to_string(), json!(4000))]
                .into_iter()
                .collect(),
            ..Default::default()
        },
        silk_core::CancelToken::new(),
    );
    let started = Instant::now();
    let mut texts = 0usize;
    let mut killed = false;
    let mut failure: Option<String> = None;
    loop {
        if !killed && (texts > 0 || started.elapsed() > Duration::from_secs(5)) {
            server.drop_now();
            killed = true;
        }
        let next = match tokio::time::timeout(Duration::from_millis(250), stream.next()).await {
            Err(_) => continue,
            Ok(next) => next,
        };
        match next {
            None => break,
            Some(Ok(ModelDelta::Text(_))) => texts += 1,
            Some(Ok(ModelDelta::Done { finish_reason })) => {
                panic!("the stream finished ({finish_reason:?}) before the server was killed")
            }
            Some(Ok(_)) => {}
            Some(Err(error)) => {
                failure = Some(error.0);
                break;
            }
        }
    }
    assert!(killed, "the stream ended before the kill");
    drop(stream);
    let message = failure.expect("a stream cut by a dead server must fail, not end quietly");
    let class = silk_core::classify_model_error(&message, false);
    println!("cut mid-stream after {texts} text delta(s): {:?} {message}", class.kind);
    assert!(class.is_retryable(), "a server killed mid-stream must classify transient: {message}");

    // The server stays dead: the loop must ask again (D87) before it gives up
    // with the transient class.
    let engine = GraphEngine::new(vec![ResolvedModel::new(Arc::new(client))]);
    let mut run = AgentLoop::new(Box::new(engine)).retry(RetryPolicy {
        retries: 2,
        base: Duration::from_millis(200),
        jitter: 0.0,
    });
    let mut events: Vec<RunEvent> = Vec::new();
    let outcome = run.run(RunInput::text("Say hello."), &mut events).await;
    match &outcome {
        RunOutcome::ModelError { kind, message } => {
            println!("after the kill: {kind:?} {message}");
            assert!(
                matches!(kind.as_str(), "transient" | "retryable"),
                "a dead server must classify transient, not {kind:?}"
            );
        }
        other => panic!("expected a transient model error, got {other:?}"),
    }
    let errors = events.iter().filter(|e| e.kind() == "error").count();
    println!("the run produced {errors} error event(s)");
    assert_eq!(
        errors,
        3,
        "one first attempt and two retries: {:?}",
        events.iter().map(|e| e.kind()).collect::<Vec<_>>()
    );
}

trait DropNow {
    fn drop_now(&mut self);
}

impl DropNow for GateServer {
    fn drop_now(&mut self) {
        if let Some(child) = self.child.as_mut() {
            let _ = child.start_kill();
        }
        self.child = None;
    }
}

/// A reminder for whoever runs the gate by hand: which GGUFs this machine
/// has, and which build of llama-server.
#[tokio::test]
#[ignore = "inspection helper, not a gate"]
async fn gate_report_what_is_available() {
    match binary() {
        Some(binary) => {
            println!("llama-server: {}", binary.display());
            report_version(&binary).await;
        }
        None => println!("llama-server: not found (set SILK_LLAMA_SERVER)"),
    }
    for name in ["SILK_TEST_GGUF", "SILK_TEST_EMBED_GGUF", "SILK_TEST_RERANK_GGUF", "SILK_TEST_LLAMA_URL"] {
        match env(name) {
            Some(value) => println!("{name} = {value}"),
            None => println!("{name} = (unset)"),
        }
    }
}

// -- the pool actor, on a real process --------------------------------------

#[tokio::test]
#[ignore = "real llama-server: set SILK_LLAMA_SERVER and SILK_TEST_EMBED_GGUF or SILK_TEST_GGUF"]
async fn gate_pool_manager_starts_reports_and_stops_a_real_server() {
    let Some(gguf) = env_path("SILK_TEST_EMBED_GGUF").or_else(|| env_path("SILK_TEST_GGUF")) else {
        skip("the pool-manager gate", &["SILK_TEST_EMBED_GGUF"]);
        return;
    };
    let Some(binary) = binary() else {
        skip("the pool-manager gate", &["SILK_LLAMA_SERVER"]);
        return;
    };
    let spec = LlamaSpec::new(&gguf).with_binary(binary).with_context(2048).embedding(true);
    let id = spec.id.clone();
    let manager = silk_models::LlamaPoolManager::new();
    let pool = match manager.ensure(spec).await {
        Ok(pool) => pool,
        Err(error) => {
            manager.shutdown().await;
            panic!("the pool did not come up: {error}");
        }
    };
    assert_eq!(pool.base_url, format!("http://127.0.0.1:{}/v1", pool.port));
    let status = manager.status().await;
    println!("{}", status.first().map(|s| s.describe()).unwrap_or_default());
    assert_eq!(status.len(), 1);
    assert_eq!(status[0].state, silk_models::PoolState::Ready);
    assert!(status[0].slots >= 1);
    assert!(manager.get(&id).await.is_some());
    // The client the manager hands out really serves the model.
    let client = pool.client();
    assert!(client.tokenize("silk").await.unwrap_or(0) > 0);
    let slot = pool.slot_for("gate-conversation");
    println!("slot for the conversation: {slot:?}");
    assert_eq!(slot, Some(0), "one slot means slot 0");
    // Eject returns a note and stops the child; nothing is left running.
    let note = manager.eject(&id).await.expect("the eject should be reported");
    println!("eject: {note}");
    manager.shutdown().await;
    assert!(manager.get(&id).await.is_none(), "the pool is gone after a shutdown");
}
