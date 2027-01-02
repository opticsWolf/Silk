// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Real runs for shared tool mounting, MCP tools and the Sub Agent.
//!
//! Every MCP run here starts the repository's own `fake-mcp-server` child
//! process under the real supervisor, and every model request is scripted
//! `silk_core::fake::FakeEngine` through the kernels' engine seams — so the
//! tests exercise the actual MCP transport, approval floor and role gate with
//! no network and no model.

use std::collections::VecDeque;
use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use futures::stream::BoxStream;
use serde_json::{json, Map, Value};
use silk_core::fake::{FakeEngine, Reply};
use silk_core::secrets::Secrets;
use silk_core::toolbox::ToolCtx;
use silk_core::{
    AgentEngine, CancelToken, Decision, DecisionRequest, FnTool, GenParams, Message, ModelError,
    QuestionAnswer, RequestStats, RunControl, ToolSchema,
};
use silk_mcp::{McpBundle, McpServerSpec, McpSessionRef, SupervisorConfig};
use silk_nodes::kernel::{ComputeOutcome, DetachedOutcome, Outputs, PortValues, SilkCx, SilkKernel};
use silk_nodes::kinds::{agent, mcp_aggregator, mount, orchestrator, role, sub_agent, toolbox, toolset};
use silk_nodes::sinks::{Frame, RecordingDetachedLive, RecordingSink};
use silk_nodes::workspace::git;
use silk_runtime::{RuntimeConfig, SilkRuntime};
use silk_wire::{RunId, ToolCall};

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

fn runtime() -> (tempfile::TempDir, Arc<SilkRuntime>) {
    let state = tempfile::tempdir().expect("a temporary state folder");
    let config = RuntimeConfig::at(state.path().join("silk")).environment_only();
    let supervisor = SupervisorConfig::new(Arc::new(Secrets::environment_only()))
        .with_backoff(Duration::from_millis(20), Duration::from_millis(100));
    let runtime = SilkRuntime::builder().config(config).mcp_config(supervisor).build().expect("a runtime");
    (state, runtime)
}

fn shutdown(runtime: &SilkRuntime) {
    let deadline = Instant::now() + Duration::from_secs(20);
    while !runtime.runs.is_empty() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    let report = runtime.shutdown_blocking().expect("the teardown runs outside a runtime");
    assert!(report.unfinished().is_empty(), "{}", report.describe());
}

fn model() -> Value {
    silk_nodes::kinds::model_wire::to_value(&silk_nodes::kinds::model_wire::pool("gguf:test", None))
}

/// The repository's own fake MCP server, built on demand into the profile the
/// test binary was built for.
fn fake_server() -> &'static str {
    static BIN: OnceLock<String> = OnceLock::new();
    BIN.get_or_init(|| {
        if let Ok(path) = std::env::var("SILK_FAKE_MCP_SERVER") {
            if !path.trim().is_empty() {
                return path;
            }
        }
        let exe = std::env::current_exe().expect("the test executable");
        let mut profile = None;
        let mut cursor = exe.parent();
        while let Some(dir) = cursor {
            if dir
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name == "debug" || name == "release")
            {
                let candidate = dir.join(format!("fake-mcp-server{}", std::env::consts::EXE_SUFFIX));
                if candidate.is_file() {
                    return candidate.display().to_string();
                }
                profile = Some(dir.to_path_buf());
                break;
            }
            cursor = dir.parent();
        }
        let profile = profile.expect("the cargo target profile folder");
        let target_dir = profile.parent().expect("the cargo target folder");
        let workspace = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut command = Command::new(std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into()));
        command
            .arg("build")
            .arg("--quiet")
            .arg("-p")
            .arg("silk-mcp")
            .arg("--bin")
            .arg("fake-mcp-server")
            .arg("--target-dir")
            .arg(target_dir)
            .current_dir(&workspace);
        if profile.file_name().and_then(|name| name.to_str()) != Some("debug") {
            command.arg("--release");
        }
        let status = command.status().expect("cargo builds the fake MCP server");
        assert!(status.success(), "building fake-mcp-server failed: {status}");
        let built = profile.join(format!("fake-mcp-server{}", std::env::consts::EXE_SUFFIX));
        assert!(built.is_file(), "the fake MCP server was not built at {}", built.display());
        built.display().to_string()
    })
}

fn start_fake_with(
    runtime: &Arc<SilkRuntime>,
    node_uid: &str,
    server_id: &str,
    env: &[(&str, &str)],
) -> Value {
    let bin = fake_server();
    let mut spec = McpServerSpec::stdio(server_id, bin, &[]);
    for (key, value) in env {
        spec.env.insert((*key).to_string(), (*value).to_string());
    }
    runtime.handle().block_on(async {
        runtime.mcp.open(node_uid, spec).await.expect("the fake MCP server opens");
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            let statuses = runtime.mcp.status(None).await;
            if statuses.iter().any(|status| {
                status.node_uid == node_uid && status.server_id == server_id && status.state.is_ready()
            }) {
                return;
            }
            assert!(Instant::now() < deadline, "the fake MCP server never became ready: {statuses:?}");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    });
    json!({
        "servers": [{"node_uid": node_uid, "server_id": server_id}],
        "disabled_servers": [],
        "disabled_tools": [],
    })
}

fn start_fake(runtime: &Arc<SilkRuntime>, node_uid: &str, server_id: &str) -> Value {
    start_fake_with(runtime, node_uid, server_id, &[])
}

fn call(id: &str, name: &str, args: Value) -> ToolCall {
    ToolCall {
        call_id: id.to_string(),
        tool_name: name.to_string(),
        tool_args: args.as_object().cloned().unwrap_or_default(),
    }
}

/// A scripted engine that shares its seen histories, schema records and
/// request count, and hands each factory call the next run's script.
#[derive(Clone)]
struct Probe {
    runs: Arc<Mutex<VecDeque<Vec<Reply>>>>,
    seen: Arc<Mutex<Vec<Vec<Message>>>>,
    schemas: Arc<Mutex<Vec<Vec<String>>>>,
    starts: Arc<AtomicUsize>,
    requests: Arc<AtomicUsize>,
    native: bool,
}

struct ProbeEngine {
    inner: FakeEngine,
    schemas: Arc<Mutex<Vec<Vec<String>>>>,
}

#[async_trait]
impl AgentEngine for ProbeEngine {
    fn stream_response<'a>(
        &'a mut self,
        gen: &'a GenParams,
        cancel: CancelToken,
    ) -> BoxStream<'a, Result<String, ModelError>> {
        self.inner.stream_response(gen, cancel)
    }

    fn append(&mut self, message: Message) {
        self.inner.append(message);
    }

    fn history(&self) -> &[Message] {
        self.inner.history()
    }

    fn replace_history_prefix(&mut self, upto: usize, summary: Message) -> usize {
        self.inner.replace_history_prefix(upto, summary);
        upto
    }

    async fn count_prompt_tokens(&self) -> Result<u64, ModelError> {
        self.inner.count_prompt_tokens().await
    }

    fn last_stats(&self) -> &RequestStats {
        self.inner.last_stats()
    }

    fn system_prompt(&self) -> Option<String> {
        self.inner.system_prompt()
    }

    fn context_length(&self) -> Option<u64> {
        self.inner.context_length()
    }

    fn model_name(&self) -> String {
        self.inner.model_name()
    }

    fn native_tools(&self) -> bool {
        self.inner.native_tools()
    }

    fn set_tool_schemas(&mut self, schemas: &[ToolSchema]) {
        self.schemas
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .push(schemas.iter().map(|schema| schema.name.clone()).collect());
        self.inner.set_tool_schemas(schemas);
    }

    fn take_tool_calls(&mut self) -> Vec<ToolCall> {
        self.inner.take_tool_calls()
    }

    fn advance_model(&mut self) -> Option<String> {
        self.inner.advance_model()
    }

    fn chain_position(&self) -> (u32, u32) {
        self.inner.chain_position()
    }

    fn can_price(&self) -> bool {
        self.inner.can_price()
    }
}

impl Probe {
    fn new(native: bool, runs: Vec<Vec<Reply>>) -> Self {
        Probe {
            runs: Arc::new(Mutex::new(runs.into())),
            seen: Arc::default(),
            schemas: Arc::default(),
            starts: Arc::default(),
            requests: Arc::default(),
            native,
        }
    }

    fn factory(&self) -> agent::EngineFactory {
        let runs = Arc::clone(&self.runs);
        let seen = Arc::clone(&self.seen);
        let schemas = Arc::clone(&self.schemas);
        let starts = Arc::clone(&self.starts);
        let requests = Arc::clone(&self.requests);
        let native = self.native;
        Arc::new(move |_model, _session, _system| {
            starts.fetch_add(1, Ordering::SeqCst);
            let script = runs
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .pop_front()
                .unwrap_or_else(|| vec![Reply::Text("(no scripted answer)".to_string())]);
            let mut engine = FakeEngine::new(script);
            engine.native = native;
            engine.prompt_tokens = Some(4);
            engine.seen = Arc::clone(&seen);
            engine.requests = Arc::clone(&requests);
            Ok(Box::new(ProbeEngine { inner: engine, schemas: Arc::clone(&schemas) }))
        })
    }

    fn history_text(&self, index: usize) -> String {
        let seen = self.seen.lock().unwrap_or_else(|error| error.into_inner());
        let Some(history) = seen.get(index) else {
            return String::new();
        };
        serde_json::to_string(history).unwrap_or_default()
    }

    fn all_history_text(&self) -> String {
        let seen = self.seen.lock().unwrap_or_else(|error| error.into_inner());
        serde_json::to_string(&*seen).unwrap_or_default()
    }

    fn schema_at(&self, index: usize) -> Vec<String> {
        self.schemas.lock().unwrap_or_else(|error| error.into_inner()).get(index).cloned().unwrap_or_default()
    }
}

fn settle(
    runtime: &SilkRuntime,
    live: &RecordingDetachedLive,
    timeout: Duration,
    mut decide: impl FnMut(&DecisionRequest) -> Decision,
) -> DetachedOutcome {
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(outcome) = live.outcome() {
            return outcome;
        }
        let open = runtime.decisions.list();
        if let Some(request) = open.first() {
            let decision = decide(request);
            assert!(runtime.decisions.answer(&request.id, decision), "answer an open decision");
            continue;
        }
        assert!(Instant::now() < deadline, "the detached run did not settle: frames={:?}", live.frames());
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn wait_until(what: &str, mut condition: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(20);
    while !condition() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn completed(outcome: DetachedOutcome) -> (Outputs, Vec<(String, Value)>, Option<Value>) {
    match outcome {
        DetachedOutcome::Complete { outputs, displays, state, .. } => (outputs, displays, state),
        other => panic!("expected a completed run, got {other:?}"),
    }
}

fn shown(displays: &[(String, Value)], name: &str) -> String {
    displays
        .iter()
        .rev()
        .find(|(shown, _)| shown == name)
        .and_then(|(_, value)| value.as_str())
        .unwrap_or_default()
        .to_string()
}

fn said(value: &Value) -> String {
    value.as_str().unwrap_or_default().trim().to_string()
}

fn last_status(sink: &RecordingSink) -> String {
    sink.last_display(agent::STATUS_CONTROL).and_then(Value::as_str).unwrap_or_default().to_string()
}

fn toolset_value(root: &Path, selection: &[&str], mcp: Option<&Value>) -> Value {
    let mut value = json!({
        "recipe": [],
        "roots": [root.display().to_string()],
        "selection": selection,
    });
    if let Some(mcp) = mcp {
        value["mcp"] = mcp.clone();
    }
    value
}

fn agent_inputs_with_toolset(toolset: Value, prompt: &str) -> PortValues {
    PortValues::new()
        .with("model_obj", model())
        .with("user_prompt", prompt)
        .with("transcript_ledger", false)
        .with("toolset", toolset)
}

fn agent_inputs(root: &Path, selection: &[&str], mcp: Option<&Value>, prompt: &str) -> PortValues {
    agent_inputs_with_toolset(toolset_value(root, selection, mcp), prompt)
}

fn sub_inputs(toolset: Value, prompt: &str) -> PortValues {
    PortValues::new()
        .with(sub_agent::PROMPT_PORT, prompt)
        .with(sub_agent::MODEL_PORT, model())
        .with(sub_agent::TOOLSET_PORT, toolset)
}

fn start_detached(
    kernel: &mut sub_agent::SubAgentKernel,
    runtime: &Arc<SilkRuntime>,
    inputs: &PortValues,
    live: &Arc<RecordingDetachedLive>,
) -> String {
    let mut sink = RecordingSink::new();
    let mut cx = SilkCx::new(runtime, "uid-sub", &mut sink).with_detached_live(live.clone());
    match kernel.compute_or_detach(inputs, &mut cx).expect("a detached sub-agent turn starts") {
        ComputeOutcome::Detached { token } => token,
        ComputeOutcome::Done(_) => panic!("the sub-agent did not detach"),
    }
}

fn start_detached_agent(
    kernel: &mut agent::AgentKernel,
    runtime: &Arc<SilkRuntime>,
    inputs: &PortValues,
    live: &Arc<RecordingDetachedLive>,
) -> String {
    start_detached_agent_titled(kernel, runtime, inputs, live, None)
}

fn start_detached_agent_titled(
    kernel: &mut agent::AgentKernel,
    runtime: &Arc<SilkRuntime>,
    inputs: &PortValues,
    live: &Arc<RecordingDetachedLive>,
    title: Option<&str>,
) -> String {
    let mut sink = RecordingSink::new();
    let mut cx = SilkCx::new(runtime, "uid-agent", &mut sink)
        .with_detached_live(live.clone())
        .with_title(title.map(str::to_string));
    match kernel.compute_or_detach(inputs, &mut cx).expect("a detached agent run starts") {
        ComputeOutcome::Detached { token } => token,
        ComputeOutcome::Done(_) => panic!("the agent did not detach"),
    }
}

fn wait_for_questions(runtime: &SilkRuntime, count: usize, what: &str) -> Vec<silk_core::QuestionRequest> {
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        let open = runtime.decisions.questions();
        if open.len() >= count {
            return open;
        }
        assert!(Instant::now() < deadline, "timed out waiting for {what}: {open:?}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

// ---------------------------------------------------------------------------
// Mount helpers
// ---------------------------------------------------------------------------

#[test]
fn mount_helpers_keep_unknown_ticks_and_expand_the_mcp_row_without_overriding_deny() {
    let bundle = McpBundle::default().with_server(McpSessionRef::new("u", "fake"));
    let checked: Vec<String> = ["mcp:*", "fake__echo", "gone__tool", "read_file"].map(String::from).to_vec();
    let available: Vec<String> = vec!["mcp:*".to_string()];
    assert_eq!(
        mount::select_ticks(&checked, &available, &bundle),
        vec!["fake__echo".to_string(), "mcp:*".to_string()]
    );
    assert_eq!(
        mount::unavailable_ticks(&checked, &available, &bundle),
        vec!["gone__tool".to_string(), "read_file".to_string()],
        "a saved tick nobody offers is remembered, never dropped"
    );
    assert_eq!(
        mount::blocked_mcp_count(&["fake__echo".into(), "fake__add".into()], &["fake__echo".into()]),
        1
    );
    assert_eq!(mount::blocked_mcp_count(&["fake__echo".into(), "fake__add".into()], &["mcp:*".into()]), 0);

    let mut role = silk_core::RoleSpec {
        name: "r".into(),
        instructions: String::new(),
        allow: Some(vec!["mcp:*".into(), "read_file".into()]),
        deny: vec!["fake__echo".into()],
        max_risk: None,
        auto_pass: None,
        max_rounds: None,
    };
    mount::apply_mounted_role(&mut role, &["fake__echo".into(), "fake__add".into()]);
    assert_eq!(role.allow, Some(vec!["fake__add".to_string(), "read_file".to_string()]));
    assert_eq!(role.deny, vec!["fake__echo".to_string()]);

    let mut denied_star = silk_core::RoleSpec {
        name: "r".into(),
        instructions: String::new(),
        allow: Some(vec!["mcp:*".into(), "fake__echo".into()]),
        deny: vec!["mcp:*".into()],
        max_risk: None,
        auto_pass: None,
        max_rounds: None,
    };
    mount::apply_mounted_role(&mut denied_star, &["fake__echo".into(), "fake__add".into()]);
    assert_eq!(denied_star.allow, Some(Vec::<String>::new()), "denying mcp:* denies every mounted MCP tool");
    assert!(denied_star.deny.contains(&"fake__echo".to_string()));
    assert!(denied_star.deny.contains(&"fake__add".to_string()));

    let line = mount::append_mcp_status(
        "one\ntwo\nthree".to_string(),
        true,
        14,
        &["a note".to_string(), "another note".to_string()],
    );
    assert!(line.lines().count() <= 4, "{line}");
    assert!(line.contains("14 MCP tools mounted"), "{line}");
}

// ---------------------------------------------------------------------------
// Agent and MCP
// ---------------------------------------------------------------------------

#[test]
fn an_agent_mounts_the_wired_server_and_calls_its_tool() {
    let (state, runtime) = runtime();
    let root = tempfile::tempdir().expect("a root");
    let bundle = start_fake(&runtime, "agent-mcp", "fake");
    let probe = Probe::new(
        true,
        vec![vec![
            Reply::Native("calling".into(), vec![call("c1", "fake__echo", json!({"text": "mounted hello"}))]),
            Reply::Text("done".into()),
        ]],
    );
    let mut kernel = agent::AgentKernel::new().with_engine_factory(probe.factory());
    let live = RecordingDetachedLive::shared();
    let inputs = agent_inputs(root.path(), &["mcp:*"], Some(&bundle), "say hello");
    let token = start_detached_agent(&mut kernel, &runtime, &inputs, &live);
    assert!(token.starts_with("agent-"), "{token}");
    let outcome = live.wait_outcome(Duration::from_secs(30)).expect("the run finishes");
    let (outputs, displays, _) = completed(outcome);
    assert_eq!(said(outputs.get(agent::RESPONSE_PORT).expect("response")), "done");
    let schema = probe.schema_at(0);
    assert_eq!(schema.len(), 14, "{schema:?}");
    assert!(schema.contains(&"fake__echo".to_string()), "{schema:?}");
    assert!(probe.history_text(1).contains("mounted hello"), "{}", probe.history_text(1));
    let status = shown(&displays, agent::STATUS_CONTROL);
    assert!(status.contains("14 MCP tools mounted"), "{status}");

    shutdown(&runtime);
    drop(state);
}

/// The node is computed once: what it hands on must already name a server that
/// was still starting when the graph ran.
#[test]
fn the_server_node_hands_on_a_server_it_has_just_started() {
    let (_state, runtime) = runtime();
    let mut sink = RecordingSink::new();
    let inputs = PortValues::new().with("server_id", "fake").with("command", fake_server());
    let outputs = {
        let mut cx = SilkCx::new(&runtime, "node-mcp", &mut sink);
        silk_nodes::kinds::mcp_server::McpServerKernel.compute(&inputs, &mut cx).expect("the node computes")
    };
    assert!(last_status(&sink).starts_with("fake: connected"), "{}", last_status(&sink));
    let bundle = outputs.get("mcp").expect("a bundle");
    assert_eq!(bundle["servers"], json!([{"node_uid": "node-mcp", "server_id": "fake"}]));
    shutdown(&runtime);
}

#[test]
fn a_missing_mcp_server_does_not_stop_a_run_and_says_which_one_and_why() {
    let (state, runtime) = runtime();
    let root = tempfile::tempdir().expect("a root");
    // A spec that can never connect: permanent Failed, with its reason.
    runtime.handle().block_on(async {
        let spec = McpServerSpec::stdio("ghost", "", &[]);
        let error = runtime.mcp.open("ghost-node", spec).await.unwrap_err();
        assert!(error.to_string().contains("command"), "{error}");
    });
    let bundle = json!({"servers": [{"node_uid": "ghost-node", "server_id": "ghost"}]});
    let probe = Probe::new(false, vec![vec![Reply::Text("still answering".into())]]);
    let mut kernel = agent::AgentKernel::new().with_engine_factory(probe.factory());
    let mut sink = RecordingSink::new();
    let outputs = {
        let mut cx = SilkCx::new(&runtime, "uid-agent", &mut sink);
        kernel
            .compute(&agent_inputs(root.path(), &["mcp:*"], Some(&bundle), "hello"), &mut cx)
            .expect("a missing server does not fail the run")
    };
    assert_eq!(said(outputs.get(agent::RESPONSE_PORT).expect("response")), "still answering");
    let status = last_status(&sink);
    assert!(status.contains("ghost"), "{status}");
    assert!(status.contains("not connected"), "{status}");
    assert!(status.contains("failed:"), "the reason a person needs: {status}");
    assert!(probe.schema_at(0).is_empty(), "nothing was mounted from a missing server");

    shutdown(&runtime);
    drop(state);
}

#[test]
fn the_aggregator_lists_live_tools_and_its_ticks_narrow_what_an_agent_mounts() {
    let (state, runtime) = runtime();
    let root = tempfile::tempdir().expect("a root");
    let bundle = start_fake(&runtime, "agg-mcp", "fake");
    let mut sink = RecordingSink::new();
    let selected = {
        let mut cx = SilkCx::new(&runtime, "uid-agg", &mut sink);
        let outputs = mcp_aggregator::McpAggregatorKernel
            .compute(
                &PortValues::new()
                    .with("mcp_in", bundle.clone())
                    .with("checked_tools", json!(["fake__echo", "fake__ghost"])),
                &mut cx,
            )
            .expect("the aggregator answers");
        outputs.get("mcp").cloned().expect("a bundle")
    };
    let status = sink.last_display("status").and_then(Value::as_str).unwrap_or_default().to_string();
    assert!(status.lines().count() <= 4, "{status}");
    assert!(status.contains("tools: "), "{status}");
    for name in ["fake__echo", "fake__add", "fake__write_file", "fake__die"] {
        assert!(status.contains(name), "{status} misses {name}");
    }
    assert!(status.contains("not on a connected server: fake__ghost"), "{status}");
    assert!(
        !selected["disabled_tools"].as_array().expect("ticks").iter().any(|name| name == "fake__echo"),
        "{selected}"
    );
    assert!(
        selected["disabled_tools"].as_array().expect("ticks").iter().any(|name| name == "fake__add"),
        "{selected}"
    );

    // What the Aggregator let through is what an agent mounting the box sees.
    let probe = Probe::new(
        true,
        vec![vec![
            Reply::Native("calling".into(), vec![call("c1", "fake__echo", json!({"text": "through"}))]),
            Reply::Text("ok".into()),
        ]],
    );
    let mut kernel = agent::AgentKernel::new().with_engine_factory(probe.factory());
    let live = RecordingDetachedLive::shared();
    let inputs = agent_inputs(root.path(), &["mcp:*"], Some(&selected), "go");
    start_detached_agent(&mut kernel, &runtime, &inputs, &live);
    let outcome = live.wait_outcome(Duration::from_secs(30)).expect("the run finishes");
    let (_, displays, _) = completed(outcome);
    let schema = probe.schema_at(0);
    assert_eq!(schema.len(), 5, "echo plus the four generated read-only tools: {schema:?}");
    assert!(schema.contains(&"fake__echo".to_string()), "{schema:?}");
    assert!(!schema.contains(&"fake__add".to_string()), "unticked in the Aggregator: {schema:?}");
    assert!(schema.contains(&"fake__list_resources".to_string()), "{schema:?}");
    assert!(probe.history_text(1).contains("through"), "{}", probe.history_text(1));
    let shown_status = shown(&displays, agent::STATUS_CONTROL);
    assert!(shown_status.contains("5 MCP tools mounted"), "{shown_status}");

    shutdown(&runtime);
    drop(state);
}

#[test]
fn a_toolbox_and_toolset_tick_the_mcp_row_and_keep_unknown_ticks() {
    let (state, runtime) = runtime();
    let root = tempfile::tempdir().expect("a root");
    let bundle = start_fake(&runtime, "ts-mcp", "fake");

    // The box itself: with the row unticked it counts what the live bundle offers.
    let mut unticked_sink = RecordingSink::new();
    {
        let mut cx = SilkCx::new(&runtime, "uid-box", &mut unticked_sink);
        toolbox::ToolboxKernel::default()
            .compute(
                &PortValues::new()
                    .with("sandbox_roots", json!([root.path().display().to_string()]))
                    .with("enabled_tools", json!(["read_file"]))
                    .with("mcp", bundle.clone()),
                &mut cx,
            )
            .expect("the box describes itself");
    }
    let unticked =
        unticked_sink.last_display("status").and_then(Value::as_str).unwrap_or_default().to_string();
    assert!(unticked.contains("14 MCP tools not ticked"), "{unticked}");

    let mut boxed_sink = RecordingSink::new();
    let boxed = {
        let mut cx = SilkCx::new(&runtime, "uid-box", &mut boxed_sink);
        toolbox::ToolboxKernel::default()
            .compute(
                &PortValues::new()
                    .with("sandbox_roots", json!([root.path().display().to_string()]))
                    .with("enabled_tools", json!(["mcp:*"]))
                    .with("mcp", bundle.clone()),
                &mut cx,
            )
            .expect("the box describes itself")
            .get("toolbox")
            .cloned()
            .expect("a toolbox")
    };
    assert_eq!(boxed["selection"], json!(["mcp:*"]), "the symbolic row stays on the wire");
    assert!(!boxed["offered"].as_array().expect("offered").iter().any(|name| name == "mcp:*"));
    let boxed_status =
        boxed_sink.last_display("status").and_then(Value::as_str).unwrap_or_default().to_string();
    assert!(!boxed_status.contains("not ticked"), "{boxed_status}");

    // The toolset: plain saved names count when the box offers the row, and a
    // name no connected server has is remembered as unavailable.
    let mut ts_sink = RecordingSink::new();
    let ts = {
        let mut cx = SilkCx::new(&runtime, "uid-set", &mut ts_sink);
        toolset::ToolsetKernel
            .compute(
                &PortValues::new()
                    .with("toolbox", boxed.clone())
                    .with("checked_tools", json!(["fake__echo", "fake__ghost", "other__gone", "read_file"])),
                &mut cx,
            )
            .expect("the toolset describes itself")
            .get("toolset")
            .cloned()
            .expect("a toolset")
    };
    assert_eq!(ts["selection"], json!(["fake__echo", "fake__ghost"]));
    assert_eq!(ts["unavailable"], json!(["other__gone", "read_file"]));
    let ts_status = ts_sink.last_display("status").and_then(Value::as_str).unwrap_or_default().to_string();
    assert!(ts_status.contains("unavailable (kept): other__gone, read_file"), "{ts_status}");
    assert!(ts_status.contains("13 MCP tools not ticked"), "{ts_status}");

    // A saved plain name on the toolset mounts exactly that one tool.
    let probe = Probe::new(
        true,
        vec![vec![
            Reply::Native("calling".into(), vec![call("c1", "fake__echo", json!({"text": "just echo"}))]),
            Reply::Text("ok".into()),
        ]],
    );
    let mut kernel = agent::AgentKernel::new().with_engine_factory(probe.factory());
    let live = RecordingDetachedLive::shared();
    let inputs = agent_inputs_with_toolset(ts, "go");
    start_detached_agent(&mut kernel, &runtime, &inputs, &live);
    let outcome = live.wait_outcome(Duration::from_secs(30)).expect("the run finishes");
    let (_, displays, _) = completed(outcome);
    let schema = probe.schema_at(0);
    assert_eq!(schema, vec!["fake__echo".to_string()], "only the saved name is mounted: {schema:?}");
    assert!(probe.history_text(1).contains("just echo"), "{}", probe.history_text(1));
    assert!(shown(&displays, agent::STATUS_CONTROL).contains("1 MCP tool mounted"));

    shutdown(&runtime);
    drop(state);
}

#[test]
fn a_role_tick_of_mcp_star_is_expanded_and_an_unticked_tool_is_not_offered() {
    let (state, runtime) = runtime();
    let root = tempfile::tempdir().expect("a root");
    let bundle = start_fake(&runtime, "role-mcp", "fake");
    let ts = toolset_value(root.path(), &["mcp:*"], Some(&bundle));

    // No tick on the role: the status counts the live tools none of which it lets through.
    let mut empty_sink = RecordingSink::new();
    {
        let mut cx = SilkCx::new(&runtime, "uid-role", &mut empty_sink);
        role::RoleKernel
            .compute(&PortValues::new().with("toolset", ts.clone()), &mut cx)
            .expect("a role describes itself");
    }
    let empty_status =
        empty_sink.last_display("status").and_then(Value::as_str).unwrap_or_default().to_string();
    assert!(empty_status.contains("0 chosen tool(s)"), "{empty_status}");
    assert!(empty_status.contains("14 MCP tools not ticked"), "{empty_status}");

    // Tick only `add`: the model is offered `add` and not `echo`.
    let mut narrow_sink = RecordingSink::new();
    let narrow = {
        let mut cx = SilkCx::new(&runtime, "uid-role", &mut narrow_sink);
        role::RoleKernel
            .compute(
                &PortValues::new()
                    .with("toolset", ts.clone())
                    .with("role_id", "adder")
                    .with("checked_tools", json!(["fake__add"])),
                &mut cx,
            )
            .expect("a role describes itself")
            .get("role")
            .cloned()
            .expect("a role")
    };
    assert_eq!(narrow["selector"]["allow_names"], json!(["fake__add"]));
    let probe = Probe::new(
        true,
        vec![vec![
            Reply::Native("adding".into(), vec![call("c1", "fake__add", json!({"a": 3, "b": 4}))]),
            Reply::Text("summed".into()),
        ]],
    );
    let mut kernel = agent::AgentKernel::new().with_engine_factory(probe.factory());
    let live = RecordingDetachedLive::shared();
    let inputs = agent_inputs_with_toolset(ts.clone(), "add 3 and 4")
        .with("role", narrow.clone())
        .with("transcript_ledger", false);
    start_detached_agent(&mut kernel, &runtime, &inputs, &live);
    let outcome = live.wait_outcome(Duration::from_secs(30)).expect("the run finishes");
    let (_, displays, _) = completed(outcome);
    assert_eq!(probe.schema_at(0), vec!["fake__add".to_string()]);
    assert!(probe.history_text(1).contains("\"content\":\"7\""), "{}", probe.history_text(1));
    assert!(shown(&displays, agent::STATUS_CONTROL).contains("14 MCP tools mounted"));

    // Allow all lets every mounted MCP tool through.
    let mut all_sink = RecordingSink::new();
    let allow_all = {
        let mut cx = SilkCx::new(&runtime, "uid-role", &mut all_sink);
        role::RoleKernel
            .compute(
                &PortValues::new()
                    .with("toolset", ts.clone())
                    .with("role_id", "open")
                    .with("allow_all", json!(true)),
                &mut cx,
            )
            .expect("a role describes itself")
            .get("role")
            .cloned()
            .expect("a role")
    };
    let all_probe = Probe::new(true, vec![vec![Reply::Text("nothing to do".into())]]);
    let mut all_kernel = agent::AgentKernel::new().with_engine_factory(all_probe.factory());
    let all_live = RecordingDetachedLive::shared();
    let all_inputs = agent_inputs_with_toolset(ts, "look").with("role", allow_all);
    start_detached_agent(&mut all_kernel, &runtime, &all_inputs, &all_live);
    let _ = all_live.wait_outcome(Duration::from_secs(30)).expect("the run finishes");
    let all_schema = all_probe.schema_at(0);
    assert!(all_schema.contains(&"fake__echo".to_string()), "{all_schema:?}");
    assert!(all_schema.contains(&"fake__write_file".to_string()), "{all_schema:?}");

    // A deny list wins even over a role's mcp:* allow row.
    let deny_probe = Probe::new(true, vec![vec![Reply::Text("looked".into())]]);
    let mut deny_kernel = agent::AgentKernel::new().with_engine_factory(deny_probe.factory());
    let deny_live = RecordingDetachedLive::shared();
    let deny_role = json!({
        "name": "careful",
        "instructions": "",
        "selector": {"allow_names": ["mcp:*"], "allow_all": false, "deny": ["fake__echo"]},
        "max_rounds": 4,
    });
    let deny_inputs =
        agent_inputs(value_root(&root), &["mcp:*"], Some(&bundle), "look").with("role", deny_role);
    start_detached_agent(&mut deny_kernel, &runtime, &deny_inputs, &deny_live);
    let _ = deny_live.wait_outcome(Duration::from_secs(30)).expect("the run finishes");
    let deny_schema = deny_probe.schema_at(0);
    assert!(deny_schema.contains(&"fake__add".to_string()), "{deny_schema:?}");
    assert!(!deny_schema.contains(&"fake__echo".to_string()), "{deny_schema:?}");

    shutdown(&runtime);
    drop(state);
}

fn value_root(root: &tempfile::TempDir) -> &Path {
    root.path()
}

// ---------------------------------------------------------------------------
// Sub Agent
// ---------------------------------------------------------------------------

#[test]
fn a_detached_sub_agent_mounts_mcp_and_outputs_only_when_finished() {
    let (state, runtime) = runtime();
    let root = tempfile::tempdir().expect("a root");
    let bundle = start_fake(&runtime, "sub-mcp", "fake");
    let probe = Probe::new(
        true,
        vec![vec![
            Reply::Native("calling".into(), vec![call("c1", "fake__echo", json!({"text": "sub hello"}))]),
            Reply::Text("sub done".into()),
        ]],
    );
    let mut kernel = sub_agent::SubAgentKernel::new().with_engine_factory(probe.factory());
    let live = RecordingDetachedLive::shared();
    let inputs = sub_inputs(toolset_value(root.path(), &["mcp:*"], Some(&bundle)), "say hello");
    let token = start_detached(&mut kernel, &runtime, &inputs, &live);
    assert!(token.starts_with("sub-agent-"), "{token}");
    assert!(live.frames().is_empty(), "nothing goes downstream before the turn ends: {:?}", live.frames());
    let outcome = live.wait_outcome(Duration::from_secs(30)).expect("the turn finishes");
    assert!(
        !live.frames().iter().any(|frame| matches!(frame, Frame::Stream { .. })),
        "a sub-agent answers once, not in deltas: {:?}",
        live.frames()
    );
    let (outputs, displays, state_value) = completed(outcome);
    assert!(state_value.is_none(), "the session store is the state, not a second copy");
    assert_eq!(said(outputs.get(sub_agent::RESPONSE_PORT).expect("response")), "sub done");
    assert_eq!(probe.schema_at(0).len(), 14);
    assert!(probe.history_text(1).contains("sub hello"), "{}", probe.history_text(1));
    let status = shown(&displays, sub_agent::STATUS_CONTROL);
    assert!(status.contains("· 14 tools"), "{status}");
    assert!(status.contains("14 MCP tools mounted"), "{status}");
    assert!(outputs.get(sub_agent::TRANSCRIPT_PORT).and_then(Value::as_array).is_some());
    wait_until("the run leaves the registry", || runtime.runs.is_empty());

    shutdown(&runtime);
    drop(state);
}

#[test]
fn a_sub_agent_without_a_live_sink_reports_a_missing_server_and_still_answers() {
    let (state, runtime) = runtime();
    let root = tempfile::tempdir().expect("a root");
    runtime.handle().block_on(async {
        let _ = runtime.mcp.open("ghost-node", McpServerSpec::stdio("ghost", "", &[])).await;
    });
    let bundle = json!({"servers": [{"node_uid": "ghost-node", "server_id": "ghost"}]});
    let probe = Probe::new(false, vec![vec![Reply::Text("still works".into())]]);
    let mut kernel = sub_agent::SubAgentKernel::new().with_engine_factory(probe.factory());
    let mut sink = RecordingSink::new();
    let outputs = {
        let mut cx = SilkCx::new(&runtime, "uid-sub", &mut sink);
        kernel
            .compute(&sub_inputs(toolset_value(root.path(), &["mcp:*"], Some(&bundle)), "hi"), &mut cx)
            .expect("a missing server is a note, not a failed turn")
    };
    assert_eq!(said(outputs.get(sub_agent::RESPONSE_PORT).expect("response")), "still works");
    let status = last_status(&sink);
    assert!(status.contains("ghost"), "{status}");
    assert!(status.contains("not connected"), "{status}");
    assert!(status.contains("failed:"), "{status}");
    assert!(status.contains("0 MCP tools mounted"), "{status}");

    shutdown(&runtime);
    drop(state);
}

#[test]
fn a_sub_agent_asks_for_mcp_approval_and_takes_the_answer() {
    for (decision, success) in [(Decision::AllowOnce, true), (Decision::deny("no writes"), false)] {
        let (state, runtime) = runtime();
        let root = tempfile::tempdir().expect("a root");
        let bundle = start_fake(&runtime, "approval-mcp", "fake");
        let probe = Probe::new(
            true,
            vec![vec![
                Reply::Native(
                    "writing".into(),
                    vec![call("c1", "fake__write_file", json!({"path": "out.txt", "text": "data"}))],
                ),
                Reply::Text("finished".into()),
            ]],
        );
        let mut kernel = sub_agent::SubAgentKernel::new().with_engine_factory(probe.factory());
        let live = RecordingDetachedLive::shared();
        let inputs = sub_inputs(toolset_value(root.path(), &["mcp:*"], Some(&bundle)), "write it");
        start_detached(&mut kernel, &runtime, &inputs, &live);
        let mut asked: Vec<DecisionRequest> = Vec::new();
        let outcome = settle(&runtime, &live, Duration::from_secs(30), |request| {
            asked.push(request.clone());
            decision.clone()
        });
        assert_eq!(asked.len(), 1, "one call asks once: {asked:?}");
        assert_eq!(asked[0].tool, "fake__write_file", "{asked:?}");
        let (_, displays, _) = completed(outcome);
        assert!(
            shown(&displays, sub_agent::STATUS_CONTROL).contains("· 14 tools"),
            "the status counts the mounted tools"
        );
        let history = probe.history_text(1);
        if success {
            assert!(history.contains("wrote 4 bytes to out.txt"), "{history}");
        } else {
            assert!(history.contains("was not approved: no writes"), "{history}");
        }
        assert!(runtime.decisions.list().is_empty(), "the question was answered and closed");
        wait_until("the sub-agent run leaves the registry", || runtime.runs.is_empty());

        shutdown(&runtime);
        drop(state);
    }
}

#[test]
fn a_sub_agent_without_a_live_sink_refuses_an_unanswered_approval_clearly() {
    let (state, runtime) = runtime();
    let root = tempfile::tempdir().expect("a root");
    let bundle = start_fake(&runtime, "refuse-mcp", "fake");
    let probe = Probe::new(
        true,
        vec![vec![
            Reply::Native(
                "writing".into(),
                vec![call("c1", "fake__write_file", json!({"path": "out.txt", "text": "data"}))],
            ),
            Reply::Text("could not write".into()),
        ]],
    );
    let mut kernel = sub_agent::SubAgentKernel::new().with_engine_factory(probe.factory());
    let mut sink = RecordingSink::new();
    let outputs = {
        let mut cx = SilkCx::new(&runtime, "uid-sub", &mut sink);
        kernel
            .compute(&sub_inputs(toolset_value(root.path(), &["mcp:*"], Some(&bundle)), "write it"), &mut cx)
            .expect("no answerer denies rather than hanging")
    };
    assert_eq!(said(outputs.get(sub_agent::RESPONSE_PORT).expect("response")), "could not write");
    let history = probe.history_text(1);
    assert!(history.contains("no one is there to answer"), "{history}");
    assert!(runtime.decisions.list().is_empty(), "nothing was left open for a person");

    shutdown(&runtime);
    drop(state);
}

#[test]
fn a_sub_agent_reads_inside_its_root_and_refuses_an_escape() {
    let (state, runtime) = runtime();
    let tmp = tempfile::tempdir().expect("a temp folder");
    let root = tmp.path().join("root");
    fs::create_dir_all(&root).expect("the root");
    fs::write(root.join("note.txt"), "hello inside the root").expect("the note");
    fs::write(tmp.path().join("secret.txt"), "TOP SECRET").expect("the secret");
    let probe = Probe::new(
        true,
        vec![vec![
            Reply::Native("reading".into(), vec![call("c1", "read_file", json!({"path": "note.txt"}))]),
            Reply::Native("escaping".into(), vec![call("c2", "read_file", json!({"path": "../secret.txt"}))]),
            Reply::Text("read it".into()),
        ]],
    );
    let mut kernel = sub_agent::SubAgentKernel::new().with_engine_factory(probe.factory());
    let mut sink = RecordingSink::new();
    let toolset = toolset_value(&root, &["read_file"], None);
    let outputs = {
        let mut cx = SilkCx::new(&runtime, "uid-sub", &mut sink);
        kernel.compute(&sub_inputs(toolset, "read both"), &mut cx).expect("the turn answers")
    };
    assert_eq!(said(outputs.get(sub_agent::RESPONSE_PORT).expect("response")), "read it");
    assert!(probe.history_text(1).contains("hello inside the root"), "{}", probe.history_text(1));
    assert!(probe.history_text(2).contains("error"), "{}", probe.history_text(2));
    assert!(!probe.all_history_text().contains("TOP SECRET"), "the secret never reached the model");
    let status = last_status(&sink);
    assert!(status.contains("· 1 tool"), "{status}");

    shutdown(&runtime);
    drop(state);
}

#[test]
fn a_sub_agent_obeys_its_role_and_counts_really_mounted_tools() {
    let (state, runtime) = runtime();
    let root = tempfile::tempdir().expect("a root");
    let probe = Probe::new(
        true,
        vec![vec![
            Reply::Native(
                "writing".into(),
                vec![call("c1", "write_file", json!({"path": "written.txt", "content": "nope"}))],
            ),
            Reply::Text("refused".into()),
        ]],
    );
    let mut kernel = sub_agent::SubAgentKernel::new().with_engine_factory(probe.factory());
    let mut sink = RecordingSink::new();
    let role = json!({
        "name": "reader",
        "instructions": "only read",
        "selector": {"allow_names": ["read_file"], "allow_all": false},
        "max_rounds": 4,
    });
    let toolset = toolset_value(root.path(), &["read_file", "write_file"], None);
    let inputs = sub_inputs(toolset, "write a file").with(sub_agent::ROLE_PORT, role);
    let outputs = {
        let mut cx = SilkCx::new(&runtime, "uid-sub", &mut sink);
        kernel.compute(&inputs, &mut cx).expect("the turn answers")
    };
    assert_eq!(said(outputs.get(sub_agent::RESPONSE_PORT).expect("response")), "refused");
    assert_eq!(probe.schema_at(0), vec!["read_file".to_string()]);
    assert!(probe.history_text(1).contains("not available to the active role"), "{}", probe.history_text(1));
    assert!(!root.path().join("written.txt").exists(), "the role refused the write");
    let status = last_status(&sink);
    assert!(
        status.contains("· 2 tools"),
        "the box mounted both; the role narrowed what is offered: {status}"
    );

    shutdown(&runtime);
    drop(state);
}

/// A role's "Highest risk" holds for the Sub Agent's own tools and for MCP
/// tools, whatever is ticked: nobody is asked and nothing runs.
#[test]
fn a_sub_agents_risk_ceiling_covers_mcp_tools() {
    let (state, runtime) = runtime();
    let root = tempfile::tempdir().expect("a root");
    let bundle = start_fake(&runtime, "risk-mcp", "fake");
    let probe = Probe::new(
        true,
        vec![vec![
            Reply::Native(
                "writing".into(),
                vec![call("c1", "fake__write_file", json!({"path": "out.txt", "text": "data"}))],
            ),
            Reply::Text("refused".into()),
        ]],
    );
    let mut kernel = sub_agent::SubAgentKernel::new().with_engine_factory(probe.factory());
    let live = RecordingDetachedLive::shared();
    let role = json!({
        "name": "careful",
        "instructions": "",
        "selector": {"allow_names": ["mcp:*", "read_file", "write_file"], "allow_all": false, "max_risk": "low"},
    });
    let toolset = toolset_value(root.path(), &["read_file", "write_file", "mcp:*"], Some(&bundle));
    let inputs = sub_inputs(toolset, "write it").with(sub_agent::ROLE_PORT, role);
    start_detached(&mut kernel, &runtime, &inputs, &live);
    let outcome = settle(&runtime, &live, Duration::from_secs(30), |request| {
        panic!("nobody is asked about a tool above the ceiling: {request:?}")
    });
    completed(outcome);
    let offered = probe.schema_at(0);
    assert!(offered.contains(&"read_file".to_string()), "{offered:?}");
    assert!(!offered.contains(&"write_file".to_string()), "{offered:?}");
    assert!(!offered.contains(&"fake__write_file".to_string()), "{offered:?}");
    assert!(probe.history_text(1).contains("above the active role's ceiling"), "{}", probe.history_text(1));

    shutdown(&runtime);
    drop(state);
}

#[test]
fn a_sub_agent_runs_its_toolsets_hooks() {
    let (state, runtime) = runtime();
    let root = tempfile::tempdir().expect("a root");
    fs::write(root.path().join("note.txt"), "hook file").expect("the note");
    let probe = Probe::new(
        true,
        vec![vec![
            Reply::Native("first".into(), vec![call("c1", "read_file", json!({"path": "note.txt"}))]),
            Reply::Native("second".into(), vec![call("c2", "read_file", json!({"path": "note.txt"}))]),
            Reply::Text("done".into()),
        ]],
    );
    let mut kernel = sub_agent::SubAgentKernel::new().with_engine_factory(probe.factory());
    let mut sink = RecordingSink::new();
    let toolset = json!({
        "recipe": [{
            "source": "hooks",
            "names": ["tool_budget"],
            "configs": {"tool_budget": {"max_calls": 1}}
        }],
        "roots": [root.path().display().to_string()],
        "selection": ["read_file"],
    });
    let outputs = {
        let mut cx = SilkCx::new(&runtime, "uid-sub", &mut sink);
        kernel.compute(&sub_inputs(toolset, "read twice"), &mut cx).expect("the turn answers")
    };
    assert_eq!(said(outputs.get(sub_agent::RESPONSE_PORT).expect("response")), "done");
    assert!(probe.history_text(1).contains("hook file"), "{}", probe.history_text(1));
    let second = probe.history_text(2);
    assert!(second.contains("Refused by a hook"), "{second}");
    assert!(second.contains("all 1 tool calls of this run are used"), "{second}");

    shutdown(&runtime);
    drop(state);
}

#[test]
fn a_sub_agent_honours_a_roles_rounds_then_the_nodes_own() {
    let (state, runtime) = runtime();
    let root = tempfile::tempdir().expect("a root");
    fs::write(root.path().join("note.txt"), "note").expect("the note");

    // Role max_rounds 1 wins over the node's control of 5.
    let role_probe = Probe::new(
        true,
        vec![vec![Reply::Native(
            "partial role".into(),
            vec![call("c1", "read_file", json!({"path": "note.txt"}))],
        )]],
    );
    let mut role_kernel = sub_agent::SubAgentKernel::new().with_engine_factory(role_probe.factory());
    let mut sink = RecordingSink::new();
    let inputs = sub_inputs(toolset_value(root.path(), &["read_file"], None), "read")
        .with(sub_agent::MAX_ROUNDS_CONTROL, json!(5))
        .with(
            sub_agent::ROLE_PORT,
            json!({"name": "short", "instructions": "", "selector": {"allow_all": true}, "max_rounds": 1}),
        );
    {
        let mut cx = SilkCx::new(&runtime, "uid-sub", &mut sink);
        role_kernel.compute(&inputs, &mut cx).expect("the turn ends at its round limit");
    }
    assert_eq!(role_probe.requests.load(Ordering::SeqCst), 1, "the role's limit won");

    // Without a role the node's max_rounds control is the limit.
    let node_probe = Probe::new(
        true,
        vec![vec![Reply::Native(
            "partial node".into(),
            vec![call("c1", "read_file", json!({"path": "note.txt"}))],
        )]],
    );
    let mut node_kernel = sub_agent::SubAgentKernel::new().with_engine_factory(node_probe.factory());
    let mut sink = RecordingSink::new();
    let inputs = sub_inputs(toolset_value(root.path(), &["read_file"], None), "read")
        .with(sub_agent::MAX_ROUNDS_CONTROL, json!(1));
    {
        let mut cx = SilkCx::new(&runtime, "uid-sub", &mut sink);
        node_kernel.compute(&inputs, &mut cx).expect("the turn ends at its round limit");
    }
    assert_eq!(node_probe.requests.load(Ordering::SeqCst), 1, "the node's control bound the loop");

    shutdown(&runtime);
    drop(state);
}

#[test]
fn a_sub_agent_takes_a_workspace_turn_in_its_worktree() {
    let (state, runtime) = runtime();
    let tmp = tempfile::tempdir().expect("a temp folder");
    let project = tmp.path().join("project");
    fs::create_dir_all(&project).expect("the project");
    git::git_ok(&project, &["init", "-q"]).expect("git init");
    git::git_ok(&project, &["config", "user.name", "Silk Test"]).expect("user name");
    git::git_ok(&project, &["config", "user.email", "silk@example.invalid"]).expect("user email");
    fs::write(project.join("README.md"), "hello project\n").expect("README");
    git::git_ok(&project, &["add", "README.md"]).expect("git add");
    git::git_ok(&project, &["commit", "-q", "-m", "initial"]).expect("initial commit");
    git::git_ok(&project, &["branch", "-M", "main"]).expect("main branch");
    let folder = tmp.path().join("wt-feature");
    let folder_text = folder.display().to_string();
    git::git_ok(&project, &["worktree", "add", "-b", "feat-one", &folder_text, "main"]).expect("worktree");
    fs::write(folder.join("worktree-only.txt"), "from the worktree").expect("worktree file");
    let workspace = json!({
        "project": project.display().to_string(),
        "folder": folder_text,
        "branch": "feat-one",
        "shared": false,
    });
    let toolset_with = |workspace: Value| {
        let mut toolset = toolset_value(&project, &["read_file"], None);
        toolset["workspace"] = workspace;
        toolset
    };

    for turn in 0..2 {
        let probe = Probe::new(
            true,
            vec![vec![
                Reply::Native(
                    "reading".into(),
                    vec![call("c1", "read_file", json!({"path": "worktree-only.txt"}))],
                ),
                Reply::Text(format!("turn {turn}")),
            ]],
        );
        let mut kernel = sub_agent::SubAgentKernel::new().with_engine_factory(probe.factory());
        let mut sink = RecordingSink::new();
        let outputs = {
            let mut cx = SilkCx::new(&runtime, "uid-sub", &mut sink);
            kernel
                .compute(&sub_inputs(toolset_with(workspace.clone()), "read the worktree"), &mut cx)
                .unwrap_or_else(|error| panic!("turn {turn} failed: {}", error.message))
        };
        assert_eq!(said(outputs.get(sub_agent::RESPONSE_PORT).expect("response")), format!("turn {turn}"));
        assert!(probe.history_text(1).contains("from the worktree"), "{}", probe.history_text(1));
    }

    let wrong = json!({
        "project": project.display().to_string(),
        "folder": folder_text,
        "branch": "other-branch",
        "shared": false,
    });
    let probe = Probe::new(false, vec![vec![Reply::Text("never".into())]]);
    let mut kernel = sub_agent::SubAgentKernel::new().with_engine_factory(probe.factory());
    let mut sink = RecordingSink::new();
    let error = {
        let mut cx = SilkCx::new(&runtime, "uid-sub", &mut sink);
        kernel
            .compute(&sub_inputs(toolset_with(wrong), "read"), &mut cx)
            .expect_err("a worktree on another branch is refused")
    };
    assert!(
        error.message.contains("is on branch 'feat-one', not branch 'other-branch'"),
        "{}",
        error.message
    );
    assert_eq!(probe.starts.load(Ordering::SeqCst), 0, "the model was never asked");

    shutdown(&runtime);
    drop(state);
}

#[test]
fn two_turns_of_one_session_do_not_overlap() {
    let (state, runtime) = runtime();
    let root = tempfile::tempdir().expect("a root");
    let bundle = start_fake_with(&runtime, "serial-mcp", "fake", &[("SILK_FAKE_SLOW_MS", "700")]);
    let session = format!("serial-{}", std::process::id());
    let first_probe = Probe::new(
        true,
        vec![vec![
            Reply::Native("waiting".into(), vec![call("c1", "fake__slow", json!({}))]),
            Reply::Text("first answer".into()),
        ]],
    );
    let second_probe = Probe::new(true, vec![vec![Reply::Text("second answer".into())]]);
    let toolset = toolset_value(root.path(), &["mcp:*"], Some(&bundle));
    let inputs =
        |prompt: &str| sub_inputs(toolset.clone(), prompt).with(sub_agent::SESSION_PORT, session.clone());

    let mut first_kernel = sub_agent::SubAgentKernel::new().with_engine_factory(first_probe.factory());
    let first_live = RecordingDetachedLive::shared();
    start_detached(&mut first_kernel, &runtime, &inputs("first prompt"), &first_live);
    wait_until("the first turn's model request", || {
        first_probe.starts.load(Ordering::SeqCst) == 1
            && first_probe.seen.lock().unwrap_or_else(|error| error.into_inner()).len() == 1
    });
    std::thread::sleep(Duration::from_millis(100));

    let mut second_kernel = sub_agent::SubAgentKernel::new().with_engine_factory(second_probe.factory());
    let second_live = RecordingDetachedLive::shared();
    start_detached(&mut second_kernel, &runtime, &inputs("second prompt"), &second_live);
    std::thread::sleep(Duration::from_millis(250));
    assert_eq!(second_probe.starts.load(Ordering::SeqCst), 0, "the second turn waited for the session");
    assert!(second_live.outcome().is_none(), "and did not answer early");

    let first = completed(first_live.wait_outcome(Duration::from_secs(30)).expect("the first turn ends"));
    assert_eq!(said(first.0.get(sub_agent::RESPONSE_PORT).expect("response")), "first answer");
    let second = completed(second_live.wait_outcome(Duration::from_secs(30)).expect("the second turn ends"));
    assert_eq!(said(second.0.get(sub_agent::RESPONSE_PORT).expect("response")), "second answer");
    assert_eq!(second_probe.starts.load(Ordering::SeqCst), 1);
    let history = second_probe.history_text(0);
    assert!(history.contains("first answer"), "the second turn restored the first: {history}");
    let transcript =
        second.0.get(sub_agent::TRANSCRIPT_PORT).and_then(Value::as_array).cloned().unwrap_or_default();
    assert_eq!(transcript.len(), 6, "the tool call and its result keep their place: {transcript:?}");
    assert_eq!(sub_agent::session_turns(&session).len(), 6);
    wait_until("both runs leave the registry", || runtime.runs.is_empty());

    shutdown(&runtime);
    drop(state);
}

#[test]
fn cancelling_a_detached_sub_agent_withdraws_its_open_question() {
    let (state, runtime) = runtime();
    let root = tempfile::tempdir().expect("a root");
    let bundle = start_fake(&runtime, "cancel-mcp", "fake");
    let session = format!("cancel-{}", std::process::id());
    let probe = Probe::new(
        true,
        vec![vec![
            Reply::Native(
                "writing".into(),
                vec![call("c1", "fake__write_file", json!({"path": "out.txt", "text": "data"}))],
            ),
            Reply::Text("never".into()),
        ]],
    );
    let mut kernel = sub_agent::SubAgentKernel::new().with_engine_factory(probe.factory());
    let live = RecordingDetachedLive::shared();
    let inputs = sub_inputs(toolset_value(root.path(), &["mcp:*"], Some(&bundle)), "write it")
        .with(sub_agent::SESSION_PORT, session.clone());
    let token = start_detached(&mut kernel, &runtime, &inputs, &live);
    wait_until("the approval question opens", || !runtime.decisions.list().is_empty());
    assert_eq!(runtime.decisions.list()[0].tool, "fake__write_file");

    {
        let mut sink = RecordingSink::new();
        let mut cx = SilkCx::new(&runtime, "uid-sub", &mut sink);
        kernel.cancel_detached(&token, &mut cx);
    }
    let outcome = live.wait_outcome(Duration::from_secs(30)).expect("a cancelled turn still settles");
    let DetachedOutcome::Failed { message } = outcome else {
        panic!("a cancelled turn fails: {outcome:?}");
    };
    assert!(message.contains("cancelled"), "{message}");
    assert_eq!(live.last_display(sub_agent::STATUS_CONTROL), Some(json!("Cancelled.")));
    wait_until("the open question is withdrawn", || runtime.decisions.list().is_empty());
    wait_until("the run leaves the registry", || runtime.runs.is_empty());
    assert!(sub_agent::session_turns(&session).is_empty(), "a cancelled turn is not stored");

    shutdown(&runtime);
    drop(state);
}

#[test]
fn an_mcp_name_never_replaces_a_kind_tool_already_on_the_box() {
    let (state, runtime) = runtime();
    let _root = tempfile::tempdir().expect("a root");
    let bundle = start_fake(&runtime, "clash-mcp", "fake");
    let mut plan = mount::ToolMount::empty();
    plan.selection = vec![mount::MCP_STAR.to_string()];
    plan.mcp = serde_json::from_value(bundle).expect("a bundle");
    plan.extras.push(
        FnTool::new("fake__echo", "The kind's own tool.", json!({"type": "object"}), |_args, _ctx| async {
            Ok("from the extra".to_string())
        })
        .arc(),
    );
    let mounted = runtime.handle().block_on(async { mount::mount(Some(&runtime), &plan).await });
    assert_eq!(mounted.mcp_tools.len(), 13, "the clashing MCP name was skipped: {:?}", mounted.mcp_tools);
    assert!(!mounted.mcp_tools.contains(&"fake__echo".to_string()));
    assert!(
        mounted.mcp_notes.iter().any(|note| note.contains("already uses") && note.contains("fake__echo")),
        "{:?}",
        mounted.mcp_notes
    );
    let tool = mounted.toolbox.get("fake__echo").expect("the kind's tool stayed").clone();
    let ctx = ToolCtx {
        call_id: "c1".into(),
        run_id: "r1".into(),
        control: RunControl::new("test"),
        signals: Default::default(),
        decisions: Default::default(),
    };
    let body = runtime
        .handle()
        .block_on(async move { tool.call(Map::new(), &ctx).await })
        .expect("the extra answers");
    assert_eq!(body, "from the extra");

    shutdown(&runtime);
    drop(state);
}

// ---------------------------------------------------------------------------
// Orchestrator workers
// ---------------------------------------------------------------------------

fn worker_row(name: &str, toolset: Value) -> Value {
    json!({
        "name": name,
        "description": "does the task",
        "role": {"name": name, "instructions": "obey the task"},
        "model": model(),
        "toolset": toolset,
        "usage_limits": null,
    })
}

#[test]
fn an_orchestrator_worker_mounts_mcp_and_calls_it_before_answering() {
    let (state, runtime) = runtime();
    let root = tempfile::tempdir().expect("a root");
    let bundle = start_fake(&runtime, "orch-mcp", "fake");
    let parent = Probe::new(
        true,
        vec![vec![
            Reply::Native(
                "delegating".into(),
                vec![call("p1", "delegate", json!({"worker": "researcher", "task": "echo it"}))],
            ),
            Reply::Text("parent done".into()),
        ]],
    );
    let worker = Probe::new(
        true,
        vec![vec![
            Reply::Native("echoing".into(), vec![call("w1", "fake__echo", json!({"text": "worker echo"}))]),
            Reply::Text("worker answer".into()),
        ]],
    );
    let mut kernel = orchestrator::OrchestratorKernel::new()
        .with_engine_factory(parent.factory())
        .with_worker_engine_factory(worker.factory());
    let live = RecordingDetachedLive::shared();
    let mut sink = RecordingSink::new();
    let inputs = PortValues::new()
        .with("model_obj", model())
        .with("user_prompt", "ask the worker")
        .with("transcript_ledger", false)
        .with(
            "workers",
            json!([worker_row("researcher", toolset_value(root.path(), &["mcp:*"], Some(&bundle)))]),
        )
        .with("max_depth", 2);
    {
        let mut cx = SilkCx::new(&runtime, "uid-orch", &mut sink).with_detached_live(live.clone());
        match kernel.compute_or_detach(&inputs, &mut cx).expect("the orchestrator starts") {
            ComputeOutcome::Detached { token } => assert!(token.starts_with("agent-"), "{token}"),
            ComputeOutcome::Done(_) => panic!("the orchestrator should detach"),
        }
    }
    let mut asked = Vec::new();
    let outcome = settle(&runtime, &live, Duration::from_secs(30), |request| {
        asked.push(request.clone());
        Decision::AllowOnce
    });
    let (outputs, displays, _) = completed(outcome);
    assert_eq!(said(outputs.get(agent::RESPONSE_PORT).expect("response")), "parent done");
    assert_eq!(asked.len(), 1, "one confirmation: {asked:?}");
    assert_eq!(asked[0].tool, silk_core::AutoPass::Low.grant_name());
    assert!(worker.history_text(1).contains("worker echo"), "{}", worker.history_text(1));
    assert!(parent.history_text(1).contains("worker answer"), "{}", parent.history_text(1));
    let events = live.streams(agent::EVENTS_PORT);
    assert!(
        events.iter().any(|event| {
            event["type"] == "worker.event"
                && event["worker"] == "researcher"
                && event["digest"].as_str().is_some_and(|digest| digest.contains("14 MCP tools mounted"))
        }),
        "{events:#?}"
    );
    assert!(shown(&displays, agent::STATUS_CONTROL).contains("Done."));

    shutdown(&runtime);
    drop(state);
}

#[test]
fn an_orchestrator_worker_obeys_its_toolsets_own_permissions() {
    let (state, runtime) = runtime();
    let root = tempfile::tempdir().expect("a root");
    let root_text = root.path().display().to_string();
    let parent = Probe::new(
        true,
        vec![vec![
            Reply::Native(
                "delegating".into(),
                vec![call("p1", "delegate", json!({"worker": "writer", "task": "write a file"}))],
            ),
            Reply::Text("parent done".into()),
        ]],
    );
    let worker = Probe::new(
        true,
        vec![vec![
            Reply::Native(
                "writing".into(),
                vec![call("w1", "write_file", json!({"path": "written.txt", "content": "nope"}))],
            ),
            Reply::Text("could not write".into()),
        ]],
    );
    let mut kernel = orchestrator::OrchestratorKernel::new()
        .with_engine_factory(parent.factory())
        .with_worker_engine_factory(worker.factory());
    let live = RecordingDetachedLive::shared();
    let mut sink = RecordingSink::new();
    let worker_toolset = json!({
        "recipe": [],
        "roots": [root_text],
        "selection": ["read_file", "write_file"],
        "permissions": {
            "root": root_text,
            "roots": [root_text],
            "entries": [{"path": root_text, "mode": "read"}]
        }
    });
    let inputs = PortValues::new()
        .with("model_obj", model())
        .with("user_prompt", "ask the writer")
        .with("transcript_ledger", false)
        .with("workers", json!([worker_row("writer", worker_toolset)]))
        .with("max_depth", 2);
    {
        let mut cx = SilkCx::new(&runtime, "uid-orch", &mut sink).with_detached_live(live.clone());
        match kernel.compute_or_detach(&inputs, &mut cx).expect("the orchestrator starts") {
            ComputeOutcome::Detached { token } => assert!(token.starts_with("agent-"), "{token}"),
            ComputeOutcome::Done(_) => panic!("the orchestrator should detach"),
        }
    }
    let mut asked = Vec::new();
    let outcome = settle(&runtime, &live, Duration::from_secs(30), |request| {
        asked.push(request.clone());
        Decision::AllowOnce
    });
    let (outputs, _, _) = completed(outcome);
    assert_eq!(said(outputs.get(agent::RESPONSE_PORT).expect("response")), "parent done");
    let write = asked.iter().find(|request| request.tool == "write_file").expect("the write was asked about");
    assert_eq!(
        write.chain,
        vec!["agent".to_string(), "writer".to_string()],
        "the worker's approval names the orchestrator and the worker"
    );
    assert!(!root.path().join("written.txt").exists(), "the read-only grant refused the write");
    let history = worker.history_text(1);
    assert!(
        history.contains("sandbox policy") || history.contains("read-only"),
        "the worker saw the permission refusal: {history}"
    );
    assert!(parent.history_text(1).contains("could not write"), "{}", parent.history_text(1));

    shutdown(&runtime);
    drop(state);
}

// ---------------------------------------------------------------------------
// ask_user and relay chains
// ---------------------------------------------------------------------------

fn titled_worker_row(name: &str, title: &str, toolset: Value) -> Value {
    let mut row = worker_row(name, toolset);
    row["title"] = json!(title);
    row
}

fn wait_for_question_prompt(
    runtime: &SilkRuntime,
    prompt: &str,
    timeout: Duration,
) -> silk_core::QuestionRequest {
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(q) = runtime.decisions.questions().into_iter().find(|q| q.prompt == prompt) {
            return q;
        }
        assert!(
            Instant::now() < deadline,
            "waiting for question {prompt:?}; open: {:?}",
            runtime.decisions.questions()
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// Wait for a question while allowing the orchestrator's own delegation
/// approvals, which are not what these tests are about.
fn wait_for_question_allowing_delegation(
    runtime: &SilkRuntime,
    prompt: &str,
    timeout: Duration,
) -> silk_core::QuestionRequest {
    let deadline = Instant::now() + timeout;
    loop {
        // Handing over is low risk, so what comes up first is the question
        // whether low-risk tools may run without asking.
        if let Some(request) = runtime.decisions.list().into_iter().find(|request| {
            request.tool.starts_with("delegate") || request.tool == silk_core::AutoPass::Low.grant_name()
        }) {
            assert!(runtime.decisions.answer(&request.id, Decision::AllowOnce), "allow delegation");
            continue;
        }
        if let Some(q) = runtime.decisions.questions().into_iter().find(|q| q.prompt == prompt) {
            return q;
        }
        assert!(
            Instant::now() < deadline,
            "waiting for question {prompt:?}; approvals: {:?}; questions: {:?}",
            runtime.decisions.list(),
            runtime.decisions.questions()
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn ask_user_picked_choice_waits_without_ending_the_run_and_answers_the_model() {
    let (state, runtime) = runtime();
    runtime.decisions.mark_typed_answers();
    let root = tempfile::tempdir().expect("a root");
    let probe = Probe::new(
        true,
        vec![vec![
            Reply::Native(
                "asking".into(),
                vec![call(
                    "ask-1",
                    "ask_user",
                    json!({
                        "prompt": "Which branch?",
                        "reason": "To know where to push.",
                        "choices": ["main", "release"]
                    }),
                )],
            ),
            Reply::Text("done: release".into()),
        ]],
    );
    let mut kernel = agent::AgentKernel::new().with_engine_factory(probe.factory());
    let live = RecordingDetachedLive::shared();
    let inputs = agent_inputs(root.path(), &["ask_user"], None, "ask me");
    let token = start_detached_agent_titled(&mut kernel, &runtime, &inputs, &live, Some("Asker"));
    let open = wait_for_questions(&runtime, 1, "the question");
    let question = &open[0];
    assert_eq!(question.prompt, "Which branch?");
    assert_eq!(question.reason.as_deref(), Some("To know where to push."));
    assert_eq!(question.choices.clone().unwrap(), vec!["main".to_string(), "release".to_string()]);
    assert_eq!(question.chain, vec!["Asker".to_string()]);
    assert!(runtime.decisions.list().is_empty(), "a question never appears as an approval");
    // Waiting on the person does not end the run.
    std::thread::sleep(Duration::from_millis(80));
    assert!(live.outcome().is_none(), "the run stays live while waiting for an answer");
    assert!(runtime.runs.get(&RunId::from(token.clone())).is_some());

    // Picking a choice is a text answer through decision.answer's registry.
    runtime
        .decisions
        .answer_question(&question.id, &QuestionAnswer::Text { text: "release".into() })
        .expect("answer the question");
    assert!(runtime.decisions.questions().is_empty());
    let outcome = live.wait_outcome(Duration::from_secs(10)).expect("the run completes after the answer");
    let (outputs, _, _) = completed(outcome);
    assert_eq!(said(outputs.get(agent::RESPONSE_PORT).expect("response")), "done: release");
    assert!(probe.schema_at(0).iter().any(|name| name == "ask_user"), "{:?}", probe.schema_at(0));
    assert!(
        probe.history_text(1).contains("release"),
        "the model saw the picked answer: {}",
        probe.history_text(1)
    );

    shutdown(&runtime);
    drop(state);
}

#[test]
fn ask_user_written_text_reaches_the_model() {
    let (state, runtime) = runtime();
    runtime.decisions.mark_typed_answers();
    let root = tempfile::tempdir().expect("a root");
    let probe = Probe::new(
        true,
        vec![vec![
            Reply::Native(
                "asking".into(),
                vec![call("ask-1", "ask_user", json!({"prompt": "Which environment should I target?"}))],
            ),
            Reply::Text("done: staging".into()),
        ]],
    );
    let mut kernel = agent::AgentKernel::new().with_engine_factory(probe.factory());
    let live = RecordingDetachedLive::shared();
    let inputs = agent_inputs(root.path(), &["ask_user"], None, "ask me");
    start_detached_agent_titled(&mut kernel, &runtime, &inputs, &live, Some("Asker"));
    let question =
        wait_for_question_prompt(&runtime, "Which environment should I target?", Duration::from_secs(10));
    assert!(question.choices.is_none());
    runtime
        .decisions
        .answer_question(&question.id, &QuestionAnswer::Text { text: "the staging cluster".into() })
        .unwrap();
    let outcome = live.wait_outcome(Duration::from_secs(10)).expect("the run completes");
    let (outputs, _, _) = completed(outcome);
    assert_eq!(said(outputs.get(agent::RESPONSE_PORT).expect("response")), "done: staging");
    assert!(
        probe.history_text(1).contains("the staging cluster"),
        "the model saw the written answer: {}",
        probe.history_text(1)
    );

    shutdown(&runtime);
    drop(state);
}

#[test]
fn ask_user_declined_says_so_and_is_not_a_yes_to_anything() {
    let (state, runtime) = runtime();
    runtime.decisions.mark_typed_answers();
    let root = tempfile::tempdir().expect("a root");
    let probe = Probe::new(
        true,
        vec![vec![
            Reply::Native(
                "asking".into(),
                vec![call("ask-1", "ask_user", json!({"prompt": "Which branch?"}))],
            ),
            Reply::Text("after decline".into()),
        ]],
    );
    let mut kernel = agent::AgentKernel::new().with_engine_factory(probe.factory());
    let live = RecordingDetachedLive::shared();
    let inputs = agent_inputs(root.path(), &["ask_user"], None, "ask me");
    start_detached_agent_titled(&mut kernel, &runtime, &inputs, &live, Some("Asker"));
    let question = wait_for_question_prompt(&runtime, "Which branch?", Duration::from_secs(10));
    runtime.decisions.answer_question(&question.id, &QuestionAnswer::Declined).unwrap();
    let outcome = live.wait_outcome(Duration::from_secs(10)).expect("the run completes");
    let (outputs, _, _) = completed(outcome);
    assert_eq!(said(outputs.get(agent::RESPONSE_PORT).expect("response")), "after decline");
    assert!(probe.history_text(1).contains("The person declined to answer."), "{}", probe.history_text(1));
    assert!(runtime.decisions.list().is_empty(), "a declined question never becomes an approval");

    shutdown(&runtime);
    drop(state);
}

#[test]
fn ask_user_stopped_run_withdraws_the_question_and_reports_the_stop() {
    let (state, runtime) = runtime();
    runtime.decisions.mark_typed_answers();
    let root = tempfile::tempdir().expect("a root");
    let probe = Probe::new(
        true,
        vec![vec![
            Reply::Native(
                "asking".into(),
                vec![call("ask-1", "ask_user", json!({"prompt": "Which branch?"}))],
            ),
            Reply::Text("never reached".into()),
        ]],
    );
    let mut kernel = agent::AgentKernel::new().with_engine_factory(probe.factory());
    let live = RecordingDetachedLive::shared();
    let inputs = agent_inputs(root.path(), &["ask_user"], None, "ask me");
    let token = start_detached_agent_titled(&mut kernel, &runtime, &inputs, &live, Some("Asker"));
    let _question = wait_for_questions(&runtime, 1, "the question");
    let handle = runtime.runs.get(&RunId::from(token.clone())).expect("the live run");
    handle.request_stop(true);
    let outcome = live.wait_outcome(Duration::from_secs(10)).expect("a stopped run ends instead of hanging");
    assert!(runtime.decisions.questions().is_empty(), "the stopped question leaves the inbox");
    assert!(runtime.decisions.list().is_empty(), "the stopped question never becomes an approval");
    if let DetachedOutcome::Complete { displays, .. } = &outcome {
        let status = displays
            .iter()
            .rev()
            .find(|(name, _)| name == agent::STATUS_CONTROL)
            .and_then(|(_, value)| value.as_str())
            .unwrap_or_default();
        assert!(status.contains("Stopped"), "the run says it was stopped: {status}");
    }
    let events = live.streams(agent::EVENTS_PORT);
    let stopped_result = events.iter().any(|event| {
        event["type"] == "tool.result"
            && event["body"]["tool_name"] == "ask_user"
            && event["body"]["error"] == true
            && event["body"]
                .get("error_message")
                .and_then(Value::as_str)
                .is_some_and(|message| message.contains("stopped") || message.contains("no answer"))
    });
    assert!(stopped_result, "the asked tool reports the stop: {events:#?}");

    shutdown(&runtime);
    drop(state);
}

#[test]
fn ask_user_without_a_host_typed_answer_statement_is_unavailable() {
    let (state, runtime) = runtime();
    // Deliberately no mark_typed_answers: an old host never announces it.
    let root = tempfile::tempdir().expect("a root");
    let probe = Probe::new(
        true,
        vec![vec![
            Reply::Native(
                "asking".into(),
                vec![call("ask-1", "ask_user", json!({"prompt": "Which branch?"}))],
            ),
            Reply::Text("after unavailable".into()),
        ]],
    );
    let mut kernel = agent::AgentKernel::new().with_engine_factory(probe.factory());
    let live = RecordingDetachedLive::shared();
    let inputs = agent_inputs(root.path(), &["ask_user"], None, "ask me");
    start_detached_agent_titled(&mut kernel, &runtime, &inputs, &live, Some("Asker"));
    let outcome = live.wait_outcome(Duration::from_secs(12)).expect("the run ends after the bounded wait");
    let (outputs, _, _) = completed(outcome);
    assert_eq!(said(outputs.get(agent::RESPONSE_PORT).expect("response")), "after unavailable");
    assert!(runtime.decisions.questions().is_empty(), "an old host never lists a question");
    assert!(
        probe.history_text(1).contains("ask_user is unavailable"),
        "the model is told nobody could show a typed answer: {}",
        probe.history_text(1)
    );

    shutdown(&runtime);
    drop(state);
}

#[test]
fn two_ask_user_calls_at_once_are_listed_together_and_answered_independently() {
    let (state, runtime) = runtime();
    runtime.decisions.mark_typed_answers();
    let root = tempfile::tempdir().expect("a root");
    let probe = Probe::new(
        true,
        vec![vec![
            Reply::Native(
                "asking twice".into(),
                vec![
                    call("ask-1", "ask_user", json!({"prompt": "First?"})),
                    call("ask-2", "ask_user", json!({"prompt": "Second?"})),
                ],
            ),
            Reply::Text("both done".into()),
        ]],
    );
    let mut kernel = agent::AgentKernel::new().with_engine_factory(probe.factory());
    let live = RecordingDetachedLive::shared();
    let inputs = agent_inputs(root.path(), &["ask_user"], None, "ask two");
    start_detached_agent_titled(&mut kernel, &runtime, &inputs, &live, Some("Asker"));
    let open = wait_for_questions(&runtime, 2, "two questions at once");
    assert_eq!(open.len(), 2, "both questions are open together: {open:?}");
    let first = open.iter().find(|q| q.prompt == "First?").expect("first question");
    let second = open.iter().find(|q| q.prompt == "Second?").expect("second question");
    assert_ne!(first.id, second.id);
    runtime.decisions.answer_question(&first.id, &QuestionAnswer::Text { text: "one".into() }).unwrap();
    assert_eq!(runtime.decisions.questions().len(), 1, "the other stays open");
    runtime.decisions.answer_question(&second.id, &QuestionAnswer::Text { text: "two".into() }).unwrap();
    let outcome = live.wait_outcome(Duration::from_secs(10)).expect("both answers finish the run");
    let (outputs, _, _) = completed(outcome);
    assert_eq!(said(outputs.get(agent::RESPONSE_PORT).expect("response")), "both done");
    let history = probe.history_text(1);
    assert!(history.contains("one") && history.contains("two"), "{history}");

    shutdown(&runtime);
    drop(state);
}

#[test]
fn answering_ask_user_does_not_approve_a_later_tool() {
    let (state, runtime) = runtime();
    runtime.decisions.mark_typed_answers();
    let root = tempfile::tempdir().expect("a root");
    let probe = Probe::new(
        true,
        vec![vec![
            Reply::Native("asking".into(), vec![call("ask-1", "ask_user", json!({"prompt": "Your name?"}))]),
            Reply::Native(
                "writing".into(),
                vec![call(
                    "write-1",
                    "write_file",
                    json!({"path": "written.txt", "content": "after the answer"}),
                )],
            ),
            Reply::Text("finished".into()),
        ]],
    );
    let mut kernel = agent::AgentKernel::new().with_engine_factory(probe.factory());
    let live = RecordingDetachedLive::shared();
    let inputs = agent_inputs(root.path(), &["ask_user", "write_file"], None, "ask then write");
    start_detached_agent_titled(&mut kernel, &runtime, &inputs, &live, Some("Asker"));
    let question = wait_for_question_prompt(&runtime, "Your name?", Duration::from_secs(10));
    assert!(runtime.decisions.list().is_empty(), "ask_user itself never asks for approval");
    runtime.decisions.answer_question(&question.id, &QuestionAnswer::Text { text: "Ada".into() }).unwrap();
    // The later write still has to be approved by a person.
    let deadline = Instant::now() + Duration::from_secs(10);
    let approval = loop {
        if let Some(request) = runtime.decisions.list().into_iter().next() {
            break request;
        }
        assert!(Instant::now() < deadline, "answering a question did not approve write_file");
        std::thread::sleep(Duration::from_millis(10));
    };
    assert!(approval.tool.contains("write_file"), "{approval:?}");
    assert_eq!(approval.chain, vec!["Asker".to_string()]);
    assert_eq!(runtime.decisions.questions().len(), 0);
    assert!(!root.path().join("written.txt").exists());
    assert!(runtime.decisions.answer(&approval.id, Decision::Deny { reason: Some("not this time".into()) }));
    let outcome = live.wait_outcome(Duration::from_secs(10)).expect("the run finishes after the denial");
    let (outputs, _, _) = completed(outcome);
    assert_eq!(said(outputs.get(agent::RESPONSE_PORT).expect("response")), "finished");
    assert!(!root.path().join("written.txt").exists(), "the write stayed denied");

    shutdown(&runtime);
    drop(state);
}

#[test]
fn depth_two_delegation_chain_carries_titles_and_unique_worker_run_ids() {
    let (state, runtime) = runtime();
    runtime.decisions.mark_typed_answers();
    let root = tempfile::tempdir().expect("a root");
    let parent_probe = Probe::new(
        true,
        vec![vec![
            Reply::Native(
                "delegating to researcher".into(),
                vec![call("p1", "delegate", json!({"worker": "researcher", "task": "run the coder"}))],
            ),
            Reply::Text("lead done".into()),
        ]],
    );
    let worker_probe = Probe::new(
        true,
        vec![
            vec![
                Reply::Native(
                    "researcher delegating to coder".into(),
                    vec![call("a1", "delegate", json!({"worker": "coder", "task": "ask the person"}))],
                ),
                Reply::Text("researcher done".into()),
            ],
            vec![
                Reply::Native(
                    "coder asking".into(),
                    vec![call("c1", "ask_user", json!({"prompt": "Which colour?"}))],
                ),
                Reply::Text("coder done".into()),
            ],
        ],
    );
    let mut kernel = orchestrator::OrchestratorKernel::new()
        .with_engine_factory(parent_probe.factory())
        .with_worker_engine_factory(worker_probe.factory());
    let live = RecordingDetachedLive::shared();
    let mut sink = RecordingSink::new();
    let coder_toolset = toolset_value(root.path(), &["ask_user"], None);
    let inputs = PortValues::new()
        .with("model_obj", model())
        .with("user_prompt", "delegate deeply")
        .with("transcript_ledger", false)
        .with(
            "workers",
            json!([
                titled_worker_row("researcher", "Researcher", Value::Null),
                titled_worker_row("coder", "Coder", coder_toolset),
            ]),
        )
        .with("max_depth", 3);
    let root_id = {
        let mut cx = SilkCx::new(&runtime, "uid-orch", &mut sink)
            .with_detached_live(live.clone())
            .with_title(Some("Lead".to_string()));
        match kernel.compute_or_detach(&inputs, &mut cx).expect("the orchestrator starts") {
            ComputeOutcome::Detached { token } => token,
            ComputeOutcome::Done(_) => panic!("the orchestrator should detach"),
        }
    };
    let question = wait_for_question_allowing_delegation(&runtime, "Which colour?", Duration::from_secs(20));
    assert_eq!(
        question.chain,
        vec!["Lead".to_string(), "Researcher".to_string(), "Coder".to_string()],
        "the chain shows the titled node at each level"
    );
    let researcher_id = format!("delegate-{root_id}-researcher");
    let coder_id = format!("delegate-{researcher_id}-coder");
    let live_ids: Vec<String> = runtime.runs.list().iter().map(|run| run.run_id().to_string()).collect();
    assert!(live_ids.contains(&root_id), "{live_ids:?}");
    assert!(live_ids.contains(&researcher_id), "{live_ids:?}");
    assert!(live_ids.contains(&coder_id), "unique per-team worker ids: {live_ids:?}");
    let asker = runtime.runs.get(&RunId::from(coder_id.clone())).expect("the coder run");
    let snapshot = asker.snapshot();
    assert_eq!(snapshot.agent, "coder");
    runtime.decisions.answer_question(&question.id, &QuestionAnswer::Text { text: "blue".into() }).unwrap();
    let outcome = live.wait_outcome(Duration::from_secs(20)).expect("the depth-two delegation completes");
    let (outputs, _, _) = completed(outcome);
    assert_eq!(said(outputs.get(agent::RESPONSE_PORT).expect("response")), "lead done");
    assert!(worker_probe.all_history_text().contains("blue"), "{}", worker_probe.all_history_text());

    shutdown(&runtime);
    drop(state);
}

fn orchestrator_inputs(worker_rows: Value) -> PortValues {
    PortValues::new()
        .with("model_obj", model())
        .with("user_prompt", "delegate")
        .with("transcript_ledger", false)
        .with("workers", worker_rows)
        .with("max_depth", 2)
}

fn start_orchestrator(
    kernel: &mut orchestrator::OrchestratorKernel,
    runtime: &Arc<SilkRuntime>,
    inputs: &PortValues,
    live: &Arc<RecordingDetachedLive>,
    title: &str,
) -> String {
    let mut sink = RecordingSink::new();
    let mut cx = SilkCx::new(runtime, "uid-orch", &mut sink)
        .with_detached_live(live.clone())
        .with_title(Some(title.to_string()));
    match kernel.compute_or_detach(inputs, &mut cx).expect("the orchestrator starts") {
        ComputeOutcome::Detached { token } => token,
        ComputeOutcome::Done(_) => panic!("the orchestrator should detach"),
    }
}

#[test]
fn two_teams_run_the_same_worker_side_by_side_and_stop_hits_only_its_own() {
    let (state, runtime) = runtime();
    runtime.decisions.mark_typed_answers();
    let root = tempfile::tempdir().expect("a root");
    let worker_row =
        titled_worker_row("researcher", "Researcher", toolset_value(root.path(), &["ask_user"], None));
    let rows = json!([worker_row]);
    let parent_script = |done: &str| {
        Probe::new(
            true,
            vec![vec![
                Reply::Native(
                    "delegating".into(),
                    vec![call("p1", "delegate", json!({"worker": "researcher", "task": "ask"}))],
                ),
                Reply::Text(done.into()),
            ]],
        )
    };
    let worker_script = |prompt: &str, done: &str| {
        Probe::new(
            true,
            vec![vec![
                Reply::Native("asking".into(), vec![call("w1", "ask_user", json!({"prompt": prompt}))]),
                Reply::Text(done.into()),
            ]],
        )
    };
    let parent1 = parent_script("team1 done");
    let parent2 = parent_script("team2 done");
    let worker1 = worker_script("team1 question?", "worker1 done");
    let worker2 = worker_script("team2 question?", "worker2 done");
    let mut kernel1 = orchestrator::OrchestratorKernel::new()
        .with_engine_factory(parent1.factory())
        .with_worker_engine_factory(worker1.factory());
    let mut kernel2 = orchestrator::OrchestratorKernel::new()
        .with_engine_factory(parent2.factory())
        .with_worker_engine_factory(worker2.factory());
    let live1 = RecordingDetachedLive::shared();
    let live2 = RecordingDetachedLive::shared();
    let inputs = orchestrator_inputs(rows);
    let root1 = start_orchestrator(&mut kernel1, &runtime, &inputs, &live1, "Team One");
    let root2 = start_orchestrator(&mut kernel2, &runtime, &inputs, &live2, "Team Two");
    let q1 = wait_for_question_allowing_delegation(&runtime, "team1 question?", Duration::from_secs(20));
    let q2 = wait_for_question_allowing_delegation(&runtime, "team2 question?", Duration::from_secs(20));
    assert_eq!(q1.chain, vec!["Team One".to_string(), "Researcher".to_string()]);
    assert_eq!(q2.chain, vec!["Team Two".to_string(), "Researcher".to_string()]);
    let child1 = format!("delegate-{root1}-researcher");
    let child2 = format!("delegate-{root2}-researcher");
    assert_ne!(child1, child2);
    let live_ids: Vec<String> = runtime.runs.list().iter().map(|run| run.run_id().to_string()).collect();
    assert!(live_ids.contains(&child1), "{live_ids:?}");
    assert!(live_ids.contains(&child2), "{live_ids:?}");

    // Stop only team one's root: its worker and question go, team two's stay.
    runtime.runs.get(&RunId::from(root1.clone())).expect("team one's run").request_stop(true);
    let outcome1 = live1.wait_outcome(Duration::from_secs(20)).expect("team one stops");
    assert!(live2.outcome().is_none(), "team two keeps running");
    assert!(
        runtime.decisions.questions().iter().all(|q| q.prompt != "team1 question?"),
        "team one's question was withdrawn"
    );
    let still_open = wait_for_question_prompt(&runtime, "team2 question?", Duration::from_secs(10));
    assert_eq!(still_open.chain, vec!["Team Two".to_string(), "Researcher".to_string()]);
    assert!(runtime.runs.get(&RunId::from(child2.clone())).is_some(), "team two's worker is still live");
    wait_until("team one's worker run ended", || runtime.runs.get(&RunId::from(child1.clone())).is_none());
    assert!(runtime.runs.get(&RunId::from(child2.clone())).is_some());
    if let DetachedOutcome::Complete { displays, .. } = &outcome1 {
        let status = displays
            .iter()
            .rev()
            .find(|(name, _)| name == agent::STATUS_CONTROL)
            .and_then(|(_, value)| value.as_str())
            .unwrap_or_default();
        assert!(!status.contains("Done."), "team one was stopped, not completed: {status}");
    }

    runtime
        .decisions
        .answer_question(&still_open.id, &QuestionAnswer::Text { text: "for team two".into() })
        .unwrap();
    let outcome2 = live2.wait_outcome(Duration::from_secs(20)).expect("team two finishes");
    let (outputs2, _, _) = completed(outcome2);
    assert_eq!(said(outputs2.get(agent::RESPONSE_PORT).expect("response")), "team2 done");
    assert!(worker2.all_history_text().contains("for team two"));
    assert!(!worker1.all_history_text().contains("for team two"));

    shutdown(&runtime);
    drop(state);
}

#[test]
fn the_same_worker_at_once_on_one_team_is_refused_clearly() {
    let (state, runtime) = runtime();
    runtime.decisions.mark_typed_answers();
    let root = tempfile::tempdir().expect("a root");
    let parent = Probe::new(
        true,
        vec![vec![
            Reply::Native(
                "delegating twice".into(),
                vec![call(
                    "p1",
                    "delegate_parallel",
                    json!({"tasks": [
                        {"worker": "researcher", "task": "one"},
                        {"worker": "researcher", "task": "two"}
                    ]}),
                )],
            ),
            Reply::Text("parent done".into()),
        ]],
    );
    let worker = Probe::new(
        true,
        vec![
            vec![
                Reply::Native("asking".into(), vec![call("w1", "ask_user", json!({"prompt": "Which one?"}))]),
                Reply::Text("worker done".into()),
            ],
            vec![
                Reply::Native("asking".into(), vec![call("w2", "ask_user", json!({"prompt": "Which one?"}))]),
                Reply::Text("worker done".into()),
            ],
        ],
    );
    let mut kernel = orchestrator::OrchestratorKernel::new()
        .with_engine_factory(parent.factory())
        .with_worker_engine_factory(worker.factory());
    let live = RecordingDetachedLive::shared();
    let rows = json!([titled_worker_row(
        "researcher",
        "Researcher",
        toolset_value(root.path(), &["ask_user"], None),
    )]);
    let inputs = orchestrator_inputs(rows);
    start_orchestrator(&mut kernel, &runtime, &inputs, &live, "Lead");
    let question = wait_for_question_allowing_delegation(&runtime, "Which one?", Duration::from_secs(20));
    assert_eq!(runtime.decisions.questions().len(), 1, "only one worker run reaches the person");
    runtime.decisions.answer_question(&question.id, &QuestionAnswer::Text { text: "one".into() }).unwrap();
    let outcome = live.wait_outcome(Duration::from_secs(20)).expect("the parent finishes");
    let (outputs, _, _) = completed(outcome);
    assert_eq!(said(outputs.get(agent::RESPONSE_PORT).expect("response")), "parent done");
    let history = parent.history_text(1);
    assert!(history.contains("already running on this team"), "{history}");
    assert!(history.contains("one"), "{history}");

    shutdown(&runtime);
    drop(state);
}

#[test]
fn a_parallel_delegation_keeps_other_answers_when_one_worker_panics() {
    let (state, runtime) = runtime();
    let parent = Probe::new(
        true,
        vec![vec![
            Reply::Native(
                "delegating three".into(),
                vec![call(
                    "p1",
                    "delegate_parallel",
                    json!({"tasks": [
                        {"worker": "first", "task": "one"},
                        {"worker": "boom", "task": "two"},
                        {"worker": "broken", "task": "three"}
                    ]}),
                )],
            ),
            Reply::Text("parent done".into()),
        ]],
    );
    let factory: agent::EngineFactory = Arc::new(|handle, _session, _system| match handle.pool_id() {
        Some("boom") => panic!("boom worker engine panicked"),
        Some("broken") => Err("broken engine refused".to_string()),
        _ => Ok(FakeEngine::new(vec![Reply::Text("good".into())]).boxed()),
    });
    let mut kernel = orchestrator::OrchestratorKernel::new()
        .with_engine_factory(parent.factory())
        .with_worker_engine_factory(factory);
    let live = RecordingDetachedLive::shared();
    let row = |name: &str, pool: &str| {
        let mut row = worker_row(name, Value::Null);
        row["model"] =
            silk_nodes::kinds::model_wire::to_value(&silk_nodes::kinds::model_wire::pool(pool, None));
        row
    };
    let rows = json!([row("first", "ok"), row("boom", "boom"), row("broken", "broken")]);
    let inputs = orchestrator_inputs(rows);
    start_orchestrator(&mut kernel, &runtime, &inputs, &live, "Lead");
    let outcome = settle(&runtime, &live, Duration::from_secs(20), |_| Decision::AllowOnce);
    let (outputs, _, _) = completed(outcome);
    assert_eq!(said(outputs.get(agent::RESPONSE_PORT).expect("response")), "parent done");
    let history = parent.all_history_text();
    let first = history.find(r"first:\ngood").unwrap_or_else(|| panic!("first answer kept: {history}"));
    let boom = history
        .find(r"boom:\nboom was cut:")
        .unwrap_or_else(|| panic!("the panicking worker is a cut answer: {history}"));
    let broken = history
        .find(r"broken:\nbroken failed:")
        .unwrap_or_else(|| panic!("the failed worker keeps its failed answer: {history}"));
    assert!(first < boom && boom < broken, "answers stay in the order asked: {history}");
    assert!(history.contains("broken engine refused"), "{history}");
    assert!(runtime.runs.is_empty());
    assert!(runtime.decisions.is_empty());

    shutdown(&runtime);
    drop(state);
}
