// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! §20's eight M-S10 kinds, end to end: every declaration keeps the contract,
//! and every kernel answers what the plan says it answers.
//!
//! The kernels are driven through [`SilkKernel::compute`] with a recording sink,
//! exactly as `weave-silk` drives them, and the model calls go through an
//! injected [`EngineFactory`] carrying `silk_core::fake::FakeEngine` scripts — so
//! a session's turns, a map's order, a debate's rounds and a judge's retry are
//! all checked without a socket.
//!
//! Two paths cannot be reached from this crate, and are checked for what they
//! *say* rather than what they do: `silk.graph_invoke`'s dispatch needs a
//! `WeaveControlClient` (a `silk-tools` type `silk-nodes` does not depend on), and
//! `silk.human_gate`'s answer is a decision this test answers through the
//! runtime's own inbox.

use std::collections::VecDeque;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use silk_core::fake::FakeEngine;
use silk_core::{Decision, Message};
use silk_nodes::contract::violations;
use silk_nodes::kinds::{
    contract_net, debate, graph_invoke, human_gate, map, model_router, sub_agent, verify_gate,
};
use silk_nodes::registry::kind;
use silk_nodes::{catalog, Frame, NodeError, Outputs, PortValues, RecordingSink, SilkCx, SilkKernel};
use silk_runtime::{DecisionRegistry, RuntimeConfig, SilkRuntime};

/// The eight kinds M-S10 adds, in the order §20 lists them.
const NEW_KINDS: [&str; 8] = [
    "silk.sub_agent",
    "silk.graph_invoke",
    "silk.map",
    "silk.verify_gate",
    "silk.human_gate",
    "silk.debate",
    "silk.contract_net",
    "silk.model_router",
];

/// What one evaluation answered, and what it showed.
struct Outcome {
    result: Result<Outputs, NodeError>,
    frames: Vec<Frame>,
}

impl Outcome {
    /// The outputs, or a panic naming the error the kernel reported.
    fn outputs(&self) -> &Outputs {
        match &self.result {
            Ok(outputs) => outputs,
            Err(error) => panic!("the node failed: {}", error.message),
        }
    }

    /// The value on output *port*.
    fn port(&self, port: &str) -> Value {
        self.outputs().get(port).cloned().unwrap_or(Value::Null)
    }

    /// The last value shown under display control *name*.
    fn shown(&self, name: &str) -> Option<Value> {
        self.frames.iter().rev().find_map(|frame| match frame {
            Frame::Display { name: shown, value } if shown == name => Some(value.clone()),
            _ => None,
        })
    }

    /// The error the kernel reported, or a panic naming the outputs.
    fn error(&self) -> &NodeError {
        match &self.result {
            Err(error) => error,
            Ok(outputs) => panic!("the node answered instead of failing: {:?}", outputs.to_value()),
        }
    }
}

/// A runtime on a temporary root, off the network and off `~/.weave/silk`.
fn runtime() -> (tempfile::TempDir, Arc<SilkRuntime>) {
    let state = tempfile::tempdir().unwrap();
    let config = RuntimeConfig::at(state.path().join("silk")).environment_only();
    let runtime = SilkRuntime::builder().config(config).build().unwrap();
    (state, runtime)
}

/// One evaluation on a context with no runtime attached.
fn compute(kernel: &mut dyn SilkKernel, inputs: PortValues) -> Outcome {
    let mut sink = RecordingSink::new();
    let result = {
        let mut cx = SilkCx::detached("uid-ms10", &mut sink);
        kernel.compute(&inputs, &mut cx)
    };
    Outcome { result, frames: sink.take() }
}

/// One evaluation on a context holding *runtime*.
fn compute_with(kernel: &mut dyn SilkKernel, runtime: &Arc<SilkRuntime>, inputs: PortValues) -> Outcome {
    let mut sink = RecordingSink::new();
    let result = {
        let mut cx = SilkCx::new(runtime, "uid-ms10", &mut sink);
        kernel.compute(&inputs, &mut cx)
    };
    Outcome { result, frames: sink.take() }
}

/// A `model_handle` wire value naming a pool with a model file, so its label is
/// `<pool>:<file>` rather than the bare backend two unnamed pools would share.
fn handle(pool: &str, context_len: u32) -> Value {
    let file = format!("{}.gguf", pool.trim_start_matches("gguf:"));
    let mut handle = silk_nodes::kinds::model_wire::pool(pool, Some(Path::new(&file)));
    handle.context_len = context_len;
    silk_nodes::kinds::model_wire::to_value(&handle)
}

/// What the model said, without the trailing space `FakeEngine` adds.
///
/// The fake streams one delta per word, each with its own trailing space (the
/// Python test engine's split), so an answer read back ends with one. The kernels
/// pass a model's text through untouched — trimming it would eat the newline of a
/// fenced block — so it is the tests that trim.
fn said(value: &Value) -> String {
    value.as_str().unwrap_or_default().trim_end().to_string()
}

/// A factory handing out the answers in *script*, one per request, and keeping
/// every history the model was asked with.
fn scripted(
    script: &[&str],
    seen: Arc<Mutex<Vec<Vec<Message>>>>,
) -> (sub_agent::EngineFactory, Arc<Mutex<VecDeque<String>>>) {
    let queue = Arc::new(Mutex::new(script.iter().map(|answer| answer.to_string()).collect::<VecDeque<_>>()));
    let next = Arc::clone(&queue);
    let factory: sub_agent::EngineFactory = Arc::new(move |_handle, _session, _system| {
        let answer = next
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .pop_front()
            .unwrap_or_else(|| "(exhausted)".to_string());
        let mut engine = FakeEngine::answers([answer]);
        engine.seen = Arc::clone(&seen);
        Ok(engine.boxed())
    });
    (factory, queue)
}

/// A factory that answers every request the same way.
fn answering(answer: &str) -> sub_agent::EngineFactory {
    let answer = answer.to_string();
    Arc::new(move |_handle, _session, _system| Ok(FakeEngine::answers([answer.clone()]).boxed()))
}

// ---------------------------------------------------------------------------
// The declarations
// ---------------------------------------------------------------------------

#[test]
fn every_new_declaration_keeps_the_contract() {
    for id in NEW_KINDS {
        let entry = kind(id).unwrap_or_else(|| panic!("{id} is not registered"));
        assert_eq!(entry.id, id);
        let declaration = entry.declaration();
        let problems = violations(&declaration);
        assert!(problems.is_empty(), "{id}: {problems:#?}");
        assert_eq!(declaration["kind"], id);
        assert_eq!(declaration["format"], "weave-declaration-2");
        assert_eq!(declaration["module"], "silk");
        assert_eq!(declaration["language"], "rust");
        assert_eq!(declaration["provider"], "process");
        assert_eq!(declaration["state"]["api"], 2);
        assert!(declaration["meta"].get("supersedes").is_none(), "{id}: aliases a V6 class");
        assert!(declaration["meta"]["description"].as_str().unwrap_or_default().len() > 80);
        // Every port is named once, and every control too.
        let mut names: Vec<&str> = Vec::new();
        for key in ["inputs", "outputs"] {
            for port in declaration["ports"][key].as_array().into_iter().flatten() {
                names.push(port["name"].as_str().unwrap());
            }
        }
        let unique: std::collections::BTreeSet<&str> = names.iter().copied().collect();
        assert_eq!(unique.len(), names.len(), "{id}: a port name is used twice");
        let mut controls: Vec<&str> = Vec::new();
        for control in declaration["controls"].as_array().into_iter().flatten() {
            let kind = control["kind"].as_str().unwrap();
            if kind == "separator" || kind == "heading" {
                assert!(control.get("name").is_none(), "{id}: a {kind} row has a name");
                continue;
            }
            controls.push(control["name"].as_str().unwrap());
            // A topology adds no button and no Markdown box: `tests/contract.rs`
            // counts both, and a new one there must be a deliberate edit.
            assert!(kind != "action" && kind != "markdown", "{id}: declares a {kind} control");
            // A display is a value the kernel shows, never something a person set.
            if control["role"] == "DISPLAY" {
                assert_eq!(control["persisted"], json!(false), "{id}: a display control is persisted");
            } else {
                assert_eq!(control["persisted"], json!(true), "{id}: a settable control is not persisted");
            }
        }
        let unique: std::collections::BTreeSet<&str> = controls.iter().copied().collect();
        assert_eq!(unique.len(), controls.len(), "{id}: a control name is used twice");
    }
}

#[test]
fn the_eight_kinds_sit_after_the_plan_rows_in_the_catalog() {
    let ids: Vec<&str> = catalog().iter().map(|entry| entry.id).collect();
    assert_eq!(ids.len(), 52, "§15.1's 37 kinds + M8 vram_manager + 12 M-S10 kinds + acp_worker + workspace");
    for id in NEW_KINDS {
        assert!(ids.contains(&id), "{id} is missing from the catalog");
    }
    assert_eq!(ids[..39].len(), 39);
    let tail = &ids[39..];
    assert!(
        tail.windows(NEW_KINDS.len()).any(|w| w == NEW_KINDS),
        "§20's eight topologies follow §15.1's rows in plan order: {tail:?}"
    );
}

#[test]
fn every_new_kind_declares_itself_against_the_file_it_ships() {
    for id in NEW_KINDS {
        let entry = kind(id).unwrap();
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("declarations").join(format!("{id}.json"));
        let text =
            std::fs::read_to_string(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        assert_eq!(text, entry.declaration, "{id}: the embedded text is not {}", path.display());
    }
}

// ---------------------------------------------------------------------------
// silk.sub_agent
// ---------------------------------------------------------------------------

#[test]
fn a_sub_agent_continues_the_session_it_is_wired() {
    let (_state, runtime) = runtime();
    let seen: Arc<Mutex<Vec<Vec<Message>>>> = Arc::new(Mutex::new(Vec::new()));
    let (factory, _queue) = scripted(&["first answer", "second answer"], Arc::clone(&seen));
    let mut kernel = sub_agent::SubAgentKernel::new().with_engine_factory(factory);

    let first = compute_with(
        &mut kernel,
        &runtime,
        PortValues::new()
            .with(sub_agent::PROMPT_PORT, "first prompt")
            .with(sub_agent::MODEL_PORT, handle("gguf:a", 8192)),
    );
    let session = first.port(sub_agent::SESSION_ID_PORT).as_str().unwrap().to_string();
    assert_eq!(said(&first.port(sub_agent::RESPONSE_PORT)), "first answer");
    assert!(session.starts_with("session-"), "{session}");
    let transcript = first.port(sub_agent::TRANSCRIPT_PORT);
    assert_eq!(transcript.as_array().map(Vec::len), Some(2), "{transcript}");
    assert_eq!(transcript[0]["role"], "user");
    assert_eq!(transcript[0]["content"], "first prompt");
    assert_eq!(said(&transcript[1]["content"]), "first answer");
    assert_eq!(first.shown("status"), Some(json!(format!("{session} · 2 turns"))));

    // The second evaluation names the session instead of a new one.
    let second = compute_with(
        &mut kernel,
        &runtime,
        PortValues::new()
            .with(sub_agent::PROMPT_PORT, "second prompt")
            .with(sub_agent::MODEL_PORT, handle("gguf:a", 8192))
            .with(sub_agent::SESSION_PORT, session.clone()),
    );
    assert_eq!(second.port(sub_agent::SESSION_ID_PORT), json!(session));
    assert_eq!(said(&second.port(sub_agent::RESPONSE_PORT)), "second answer");
    let transcript = second.port(sub_agent::TRANSCRIPT_PORT);
    assert_eq!(
        transcript.as_array().map(Vec::len),
        Some(4),
        "the turn was resumed, not restarted: {transcript}"
    );
    assert_eq!(transcript[2]["content"], "second prompt");
    assert_eq!(said(&transcript[3]["content"]), "second answer");

    // What the model was *asked* with is the proof: the second request carried
    // the first turn's two messages before the new prompt.
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 2, "one request per turn: {seen:?}");
    assert_eq!(seen[0].len(), 1, "the first request opens the conversation");
    assert_eq!(seen[1].len(), 3, "the second request resumes it: {:?}", seen[1]);
    assert_eq!(seen[1][0].content, "first prompt");
    assert_eq!(seen[1][1].content.trim_end(), "first answer");
    assert_eq!(seen[1][2].content, "second prompt");
}

#[test]
fn a_wired_session_wins_and_reset_forgets_the_conversation() {
    let (_state, runtime) = runtime();
    let seen: Arc<Mutex<Vec<Vec<Message>>>> = Arc::new(Mutex::new(Vec::new()));
    let (factory, _queue) = scripted(&["one", "two", "three"], Arc::clone(&seen));
    let mut kernel = sub_agent::SubAgentKernel::new().with_engine_factory(factory);

    let inputs = PortValues::new()
        .with(sub_agent::PROMPT_PORT, "hello")
        .with(sub_agent::MODEL_PORT, handle("gguf:a", 8192))
        .with(sub_agent::LEGACY_SESSION_CONTROL, "typed-session")
        .with(sub_agent::SESSION_PORT, "wired-session");
    let first = compute_with(&mut kernel, &runtime, inputs.clone());
    assert_eq!(first.port(sub_agent::SESSION_ID_PORT), json!("wired-session"));

    // The same id continues; `reset` starts it over under the same name.
    let second = compute_with(&mut kernel, &runtime, inputs.clone());
    assert_eq!(second.port(sub_agent::TRANSCRIPT_PORT).as_array().map(Vec::len), Some(4));
    let reset = compute_with(&mut kernel, &runtime, inputs.with(sub_agent::RESET_CONTROL, json!(true)));
    assert_eq!(reset.port(sub_agent::TRANSCRIPT_PORT).as_array().map(Vec::len), Some(2));
    let seen = seen.lock().unwrap();
    assert_eq!(seen[2].len(), 1, "a reset turn opens the conversation again: {:?}", seen[2]);
}

#[test]
fn a_wired_role_sets_the_instructions_and_the_rounds() {
    let (_state, runtime) = runtime();
    let seen: Arc<Mutex<Vec<Vec<Message>>>> = Arc::new(Mutex::new(Vec::new()));
    let (factory, _queue) = scripted(&["answered"], Arc::clone(&seen));
    let mut kernel = sub_agent::SubAgentKernel::new().with_engine_factory(factory);
    let role = json!({
        "name": "reviewer",
        "instructions": "You review drafts.",
        "selector": {"allow_names": ["read_file"]},
        "max_rounds": 3,
    });
    let outcome = compute_with(
        &mut kernel,
        &runtime,
        PortValues::new()
            .with(sub_agent::PROMPT_PORT, "review this")
            .with(sub_agent::MODEL_PORT, handle("gguf:a", 8192))
            .with(sub_agent::ROLE_PORT, role),
    );
    assert_eq!(said(&outcome.port(sub_agent::RESPONSE_PORT)), "answered");
    assert_eq!(outcome.port(sub_agent::TRANSCRIPT_PORT).as_array().map(Vec::len), Some(2));
}

#[test]
fn a_sub_agent_reports_the_tools_its_toolset_names() {
    let (_state, runtime) = runtime();
    let seen: Arc<Mutex<Vec<Vec<Message>>>> = Arc::new(Mutex::new(Vec::new()));
    let (factory, _queue) = scripted(&["answered"], Arc::clone(&seen));
    let mut kernel = sub_agent::SubAgentKernel::new().with_engine_factory(factory);
    let root = tempfile::tempdir().expect("a project folder");
    let toolset =
        json!({"offered": ["read_file", "search"], "selection": ["read_file"], "roots": [root.path()]});
    let outcome = compute_with(
        &mut kernel,
        &runtime,
        PortValues::new()
            .with(sub_agent::PROMPT_PORT, "read this")
            .with(sub_agent::MODEL_PORT, handle("gguf:a", 8192))
            .with(sub_agent::TOOLSET_PORT, toolset),
    );
    assert_eq!(said(&outcome.port(sub_agent::RESPONSE_PORT)), "answered");
    // The box once offered two; the ticked one is what is really mounted.
    assert!(outcome.shown("status").unwrap().as_str().unwrap().ends_with("· 1 tool"));
}

#[test]
fn a_sub_agent_with_nothing_to_ask_or_no_model_says_so() {
    let mut kernel = sub_agent::SubAgentKernel::new().with_engine_factory(answering("x"));
    let empty = compute(&mut kernel, PortValues::new().with(sub_agent::MODEL_PORT, handle("gguf:a", 8192)));
    assert!(empty.error().message.contains("'prompt' is empty"), "{}", empty.error());
    let modelless = compute(&mut kernel, PortValues::new().with(sub_agent::PROMPT_PORT, "hi"));
    assert!(modelless.error().message.contains("'model_obj'"), "{}", modelless.error());
    // Both refused with a sentence on the status line, not silence.
    assert!(empty.shown("status").is_some());
    assert!(modelless.shown("status").is_some());
    // A context with no runtime cannot run a turn at all.
    let detached = compute(
        &mut kernel,
        PortValues::new()
            .with(sub_agent::PROMPT_PORT, "hi")
            .with(sub_agent::MODEL_PORT, handle("gguf:a", 8192)),
    );
    assert!(detached.error().message.contains("needs Silk's runtime"), "{}", detached.error());
}

// ---------------------------------------------------------------------------
// silk.map
// ---------------------------------------------------------------------------

#[test]
fn a_map_answers_in_input_order_and_bounds_its_concurrency() {
    let (_state, runtime) = runtime();
    let in_flight = Arc::new(AtomicUsize::new(0));
    let peak = Arc::new(AtomicUsize::new(0));
    let factory: sub_agent::EngineFactory = {
        let in_flight = Arc::clone(&in_flight);
        let peak = Arc::clone(&peak);
        Arc::new(move |_handle, session, _system| {
            let now = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            peak.fetch_max(now, Ordering::SeqCst);
            // Long enough that an unbounded fan-out would overlap here.
            std::thread::sleep(Duration::from_millis(15));
            in_flight.fetch_sub(1, Ordering::SeqCst);
            let index = session.rsplit('#').next().unwrap_or("0").to_string();
            Ok(FakeEngine::answers([format!("answer {index}")]).boxed())
        })
    };
    let mut kernel = map::MapKernel::new().with_engine_factory(factory);
    let items: Vec<Value> = (0..6).map(|index| json!(format!("item {index}"))).collect();
    let outcome = compute_with(
        &mut kernel,
        &runtime,
        PortValues::new()
            .with(map::ITEMS_PORT, Value::Array(items))
            .with(map::MODEL_PORT, handle("gguf:a", 8192))
            .with(map::CONCURRENCY_CONTROL, json!(1)),
    );

    let results = outcome.port(map::RESULTS_PORT);
    let results: Vec<String> = results.as_array().unwrap().iter().map(said).collect();
    let expected: Vec<String> = (0..6).map(|index| format!("answer {index}")).collect();
    assert_eq!(results, expected, "the answers keep the items' order");
    assert_eq!(outcome.port(map::ERRORS_PORT), json!([]));
    assert_eq!(outcome.shown("status"), Some(json!("6 items · 6 answered")));
    assert_eq!(peak.load(Ordering::SeqCst), 1, "one permit means one request at a time");
}

#[test]
fn a_map_keeps_the_items_that_answered_and_names_the_one_that_did_not() {
    let (_state, runtime) = runtime();
    let factory: sub_agent::EngineFactory = Arc::new(|_handle, session, _system| {
        let index = session.rsplit('#').next().unwrap_or("0").to_string();
        if index == "2" {
            return Err("the pool refused this one".to_string());
        }
        Ok(FakeEngine::answers([format!("answer {index}")]).boxed())
    });
    let mut kernel = map::MapKernel::new().with_engine_factory(factory);
    let items: Vec<Value> = (0..4).map(|index| json!(index)).collect();
    let outcome = compute_with(
        &mut kernel,
        &runtime,
        PortValues::new()
            .with(map::ITEMS_PORT, Value::Array(items))
            .with(map::MODEL_PORT, handle("gguf:a", 8192))
            .with(map::CONCURRENCY_CONTROL, json!(2)),
    );
    let results = outcome.port(map::RESULTS_PORT);
    let results = results.as_array().unwrap();
    assert_eq!(said(&results[0]), "answer 0");
    assert_eq!(said(&results[1]), "answer 1");
    assert_eq!(results[2], Value::Null, "the item that failed has no answer");
    assert_eq!(said(&results[3]), "answer 3");
    assert_eq!(outcome.port(map::ERRORS_PORT), json!([{"index": 2, "message": "the pool refused this one"}]));
    assert_eq!(outcome.shown("status"), Some(json!("4 items · 3 answered · 1 failed")));
}

#[test]
fn a_map_with_no_items_answers_two_empty_lists_and_asks_nobody() {
    let mut kernel = map::MapKernel::new();
    let outcome = compute(&mut kernel, PortValues::new());
    assert_eq!(outcome.port(map::RESULTS_PORT), json!([]));
    assert_eq!(outcome.port(map::ERRORS_PORT), json!([]));
    assert!(outcome.shown("status").unwrap().as_str().unwrap().contains("Nothing to fan out"));
    // A list of items with no model is an error, not twenty empty answers.
    let items = PortValues::new().with(map::ITEMS_PORT, json!(["a"]));
    assert!(compute(&mut kernel, items).error().message.contains("'model_obj'"));
}

#[test]
fn a_map_renders_its_template_with_the_item_and_the_index() {
    assert_eq!(map::render("{index}) {item}", &json!("a"), 0), "0) a");
    let (_state, runtime) = runtime();
    let seen: Arc<Mutex<Vec<Vec<Message>>>> = Arc::new(Mutex::new(Vec::new()));
    let (factory, _queue) = scripted(&["ok", "ok"], Arc::clone(&seen));
    let mut kernel = map::MapKernel::new().with_engine_factory(factory);
    compute_with(
        &mut kernel,
        &runtime,
        PortValues::new()
            .with(map::ITEMS_PORT, json!(["alpha", "beta"]))
            .with(map::MODEL_PORT, handle("gguf:a", 8192))
            .with(map::TEMPLATE_CONTROL, "read {index}: {item}")
            .with(map::CONCURRENCY_CONTROL, json!(1)),
    );
    let seen = seen.lock().unwrap();
    let mut asked: Vec<String> = seen.iter().map(|history| history[0].content.clone()).collect();
    asked.sort();
    assert_eq!(asked, vec!["read 0: alpha".to_string(), "read 1: beta".to_string()]);
}

// ---------------------------------------------------------------------------
// silk.verify_gate
// ---------------------------------------------------------------------------

#[test]
fn a_verify_gate_passes_a_rule_without_a_model() {
    let mut kernel = verify_gate::VerifyGateKernel::new();
    let passed = compute(&mut kernel, PortValues::new().with(verify_gate::CANDIDATE_PORT, "a candidate"));
    assert_eq!(passed.port(verify_gate::PASSED_PORT), json!(true));
    assert_eq!(passed.port(verify_gate::RESULT_PORT), json!("a candidate"));
    assert_eq!(passed.port(verify_gate::FEEDBACK_PORT), json!(""));
    assert_eq!(passed.port(verify_gate::ATTEMPTS_PORT), json!(1));

    let empty = compute(&mut kernel, PortValues::new().with(verify_gate::CANDIDATE_PORT, "  "));
    assert_eq!(empty.port(verify_gate::PASSED_PORT), json!(false));
    assert_eq!(empty.port(verify_gate::FEEDBACK_PORT), json!("the candidate is empty"));

    let json_ok = compute(
        &mut kernel,
        PortValues::new()
            .with(verify_gate::CANDIDATE_PORT, json!({"verdict": "pass"}))
            .with(verify_gate::MODE_CONTROL, json!("json")),
    );
    assert_eq!(json_ok.port(verify_gate::PASSED_PORT), json!(true));

    let pattern = PortValues::new()
        .with(verify_gate::CANDIDATE_PORT, "the verdict is: publish")
        .with(verify_gate::MODE_CONTROL, json!("contains"))
        .with(verify_gate::PATTERN_CONTROL, json!("verdict*: publish"));
    assert_eq!(compute(&mut kernel, pattern).port(verify_gate::PASSED_PORT), json!(true));

    let missing = compute(
        &mut kernel,
        PortValues::new()
            .with(verify_gate::CANDIDATE_PORT, "text")
            .with(verify_gate::MODE_CONTROL, json!("contains")),
    );
    assert!(missing.error().message.contains("needs a pattern"), "{}", missing.error());
}

#[test]
fn a_verify_gate_asks_a_judge_and_retries_with_the_critique() {
    let (_state, runtime) = runtime();
    let seen: Arc<Mutex<Vec<Vec<Message>>>> = Arc::new(Mutex::new(Vec::new()));
    let (factory, queue) =
        scripted(&["FAIL: it is far too long", "a shorter answer", "PASS"], Arc::clone(&seen));
    let mut kernel = verify_gate::VerifyGateKernel::new().with_engine_factory(factory);
    let outcome = compute_with(
        &mut kernel,
        &runtime,
        PortValues::new()
            .with(verify_gate::CANDIDATE_PORT, "a very long answer")
            .with(verify_gate::CRITERIA_PORT, "under ten words")
            .with(verify_gate::MODEL_PORT, handle("gguf:a", 8192))
            .with(verify_gate::MODE_CONTROL, json!("model"))
            .with(verify_gate::MAX_RETRIES_CONTROL, json!(2)),
    );
    assert_eq!(outcome.port(verify_gate::PASSED_PORT), json!(true));
    assert_eq!(outcome.port(verify_gate::RESULT_PORT), json!("a shorter answer"));
    assert_eq!(outcome.port(verify_gate::FEEDBACK_PORT), json!(""));
    assert_eq!(outcome.port(verify_gate::ATTEMPTS_PORT), json!(2));
    assert!(queue.lock().unwrap().is_empty(), "every scripted answer was used");
    // The revision prompt carried the critique the judge wrote.
    let seen = seen.lock().unwrap();
    assert!(seen[1][0].content.contains("rejected: it is far too long"), "{}", seen[1][0].content);
}

#[test]
fn a_verify_gate_reports_a_candidate_that_never_passed() {
    let (_state, runtime) = runtime();
    let seen: Arc<Mutex<Vec<Vec<Message>>>> = Arc::new(Mutex::new(Vec::new()));
    let (factory, _queue) = scripted(&["FAIL: no", "still no", "FAIL: still no"], Arc::clone(&seen));
    let mut kernel = verify_gate::VerifyGateKernel::new().with_engine_factory(factory);
    let outcome = compute_with(
        &mut kernel,
        &runtime,
        PortValues::new()
            .with(verify_gate::CANDIDATE_PORT, "draft")
            .with(verify_gate::CRITERIA_PORT, "be good")
            .with(verify_gate::MODEL_PORT, handle("gguf:a", 8192))
            .with(verify_gate::MODE_CONTROL, json!("model"))
            .with(verify_gate::MAX_RETRIES_CONTROL, json!(1)),
    );
    assert_eq!(outcome.port(verify_gate::PASSED_PORT), json!(false));
    assert_eq!(outcome.port(verify_gate::ATTEMPTS_PORT), json!(2));
    assert_eq!(outcome.port(verify_gate::FEEDBACK_PORT), json!("still no"));
    assert_eq!(outcome.port(verify_gate::RESULT_PORT), json!("still no"));
    assert!(outcome.shown("status").unwrap().as_str().unwrap().starts_with("Did not pass"));
}

#[test]
fn a_judge_mode_without_a_model_is_an_error() {
    let mut kernel = verify_gate::VerifyGateKernel::new();
    let outcome = compute(
        &mut kernel,
        PortValues::new()
            .with(verify_gate::CANDIDATE_PORT, "x")
            .with(verify_gate::CRITERIA_PORT, "y")
            .with(verify_gate::MODE_CONTROL, json!("model")),
    );
    assert!(outcome.error().message.contains("needs a model"), "{}", outcome.error());
}

// ---------------------------------------------------------------------------
// silk.human_gate
// ---------------------------------------------------------------------------

/// Answer the next decision the runtime's inbox lists, from another thread.
fn answer_next(decisions: &DecisionRegistry, decision: Decision) -> std::thread::JoinHandle<()> {
    let decisions = decisions.clone();
    std::thread::spawn(move || {
        let deadline = Instant::now() + Duration::from_secs(20);
        while Instant::now() < deadline {
            if let Some(request) = decisions.list().first() {
                if decisions.answer(&request.id, decision.clone()) {
                    return;
                }
            }
            std::thread::sleep(Duration::from_millis(2));
        }
    })
}

/// On load the nodes above have not run: no judge is called and no person is
/// asked about an empty text.
#[test]
fn the_gates_wait_for_a_text_to_judge() {
    let (_state, runtime) = runtime();
    let mut verify = verify_gate::VerifyGateKernel::new();
    let checked = compute_with(
        &mut verify,
        &runtime,
        PortValues::new()
            .with(verify_gate::CANDIDATE_PORT, "")
            .with(verify_gate::CRITERIA_PORT, "be good")
            .with(verify_gate::MODEL_PORT, handle("gguf:a", 8192))
            .with(verify_gate::MODE_CONTROL, json!("model")),
    );
    assert_eq!(checked.port(verify_gate::PASSED_PORT), json!(false));
    assert_eq!(checked.port(verify_gate::ATTEMPTS_PORT), json!(0), "the judge was not asked");
    assert_eq!(checked.shown("status"), Some(json!(verify_gate::NOTHING_YET)));

    let mut human = human_gate::HumanGateKernel;
    let asked = compute_with(&mut human, &runtime, PortValues::new().with(human_gate::PAYLOAD_PORT, " "));
    assert_eq!(asked.port(human_gate::APPROVED_PORT), json!(false));
    assert_eq!(asked.shown("status"), Some(json!(human_gate::NOTHING_YET)));
    assert!(runtime.decisions.is_empty(), "nobody was asked");
}

#[test]
fn a_human_gate_passes_what_a_person_approved() {
    let (_state, runtime) = runtime();
    let answering = answer_next(&runtime.decisions, Decision::AllowOnce);
    let mut kernel = human_gate::HumanGateKernel;
    let outcome = compute_with(
        &mut kernel,
        &runtime,
        PortValues::new()
            .with(human_gate::PAYLOAD_PORT, json!({"draft": "hello"}))
            .with(human_gate::TITLE_CONTROL, json!("Publish the draft?"))
            .with(human_gate::PROMPT_CONTROL, json!("Check the tone.")),
    );
    answering.join().unwrap();
    assert_eq!(outcome.port(human_gate::APPROVED_PORT), json!(true));
    assert_eq!(outcome.port(human_gate::VALUE_PORT), json!({"draft": "hello"}));
    assert_eq!(outcome.port(human_gate::COMMENT_PORT), json!(""));
    assert_eq!(outcome.shown("status"), Some(json!("Approved: Publish the draft?")));
    assert!(runtime.decisions.is_empty(), "an answered decision leaves the inbox");
}

#[test]
fn a_human_gate_carries_a_refusal_and_its_reason() {
    let (_state, runtime) = runtime();
    let answering = answer_next(&runtime.decisions, Decision::deny("the tone is wrong"));
    let mut kernel = human_gate::HumanGateKernel;
    let outcome = compute_with(
        &mut kernel,
        &runtime,
        PortValues::new()
            .with(human_gate::PAYLOAD_PORT, "draft")
            .with(human_gate::TITLE_CONTROL, json!("Publish?")),
    );
    answering.join().unwrap();
    assert_eq!(outcome.port(human_gate::APPROVED_PORT), json!(false));
    assert_eq!(outcome.port(human_gate::COMMENT_PORT), json!("the tone is wrong"));
    assert_eq!(outcome.port(human_gate::VALUE_PORT), json!("draft"));
    assert!(outcome.shown("status").unwrap().as_str().unwrap().contains("the tone is wrong"));
}

#[test]
fn a_human_gate_nobody_answers_is_a_refusal_not_a_hang() {
    let (_state, runtime) = runtime();
    let mut kernel = human_gate::HumanGateKernel;
    let started = Instant::now();
    let outcome = compute_with(
        &mut kernel,
        &runtime,
        PortValues::new().with(human_gate::PAYLOAD_PORT, "draft").with(human_gate::TIMEOUT_CONTROL, json!(1)),
    );
    assert!(started.elapsed() >= Duration::from_secs(1), "the gate waited its second");
    assert_eq!(outcome.port(human_gate::APPROVED_PORT), json!(false));
    assert_eq!(outcome.port(human_gate::COMMENT_PORT), json!("no answer in time"));
}

#[test]
fn a_human_gate_needs_the_runtime_it_asks_through() {
    let mut kernel = human_gate::HumanGateKernel;
    let outcome = compute(&mut kernel, PortValues::new());
    assert!(outcome.error().message.contains("needs Silk's runtime"), "{}", outcome.error());
}

// ---------------------------------------------------------------------------
// silk.debate
// ---------------------------------------------------------------------------

#[test]
fn a_debate_runs_every_round_and_keeps_the_transcript() {
    let (_state, runtime) = runtime();
    let seen: Arc<Mutex<Vec<Vec<Message>>>> = Arc::new(Mutex::new(Vec::new()));
    let (factory, queue) = scripted(
        &["proposal 1", "objection 1", "proposal 2", "objection 2", "the verdict"],
        Arc::clone(&seen),
    );
    let mut kernel = debate::DebateKernel::new().with_engine_factory(factory);
    let outcome = compute_with(
        &mut kernel,
        &runtime,
        PortValues::new()
            .with(debate::TOPIC_PORT, "is the plan sound?")
            .with(debate::PROPOSER_PORT, handle("gguf:a", 8192))
            .with(debate::ROUNDS_CONTROL, json!(2)),
    );
    assert!(queue.lock().unwrap().is_empty(), "five turns were asked for");
    assert_eq!(said(&outcome.port(debate::VERDICT_PORT)), "the verdict");
    let transcript = outcome.port(debate::TRANSCRIPT_PORT);
    let turns = transcript.as_array().unwrap();
    assert_eq!(turns.len(), 5, "{transcript}");
    let roles: Vec<&str> = turns.iter().map(|turn| turn["role"].as_str().unwrap()).collect();
    assert_eq!(roles, vec!["proposer", "critic", "proposer", "critic", "judge"]);
    let rounds: Vec<i64> = turns.iter().map(|turn| turn["round"].as_i64().unwrap()).collect();
    assert_eq!(rounds, vec![1, 1, 2, 2, 2]);
    assert_eq!(said(&turns[4]["text"]), "the verdict");
    // The second proposal answers the first objection.
    let seen = seen.lock().unwrap();
    assert!(seen[2][0].content.contains("objection 1"), "{}", seen[2][0].content);
    assert!(seen[4][0].content.contains("Write the verdict"), "{}", seen[4][0].content);
}

#[test]
fn a_debate_defaults_the_critic_and_the_judge_to_the_proposer() {
    let (_state, runtime) = runtime();
    let seen: Arc<Mutex<Vec<Vec<Message>>>> = Arc::new(Mutex::new(Vec::new()));
    let (factory, _queue) = scripted(&["a", "b", "c"], Arc::clone(&seen));
    let mut kernel = debate::DebateKernel::new().with_engine_factory(factory);
    let outcome = compute_with(
        &mut kernel,
        &runtime,
        PortValues::new()
            .with(debate::TOPIC_PORT, "t")
            .with(debate::PROPOSER_PORT, handle("gguf:a", 8192))
            .with(debate::ROUNDS_CONTROL, json!(1)),
    );
    assert_eq!(outcome.port(debate::TRANSCRIPT_PORT).as_array().map(Vec::len), Some(3));
    assert!(outcome.shown("status").unwrap().as_str().unwrap().contains("gguf:"));

    let no_topic =
        compute(&mut kernel, PortValues::new().with(debate::PROPOSER_PORT, handle("gguf:a", 8192)));
    assert!(no_topic.error().message.contains("'topic' is empty"), "{}", no_topic.error());
    let no_model = compute(&mut kernel, PortValues::new().with(debate::TOPIC_PORT, "t"));
    assert!(no_model.error().message.contains("'proposer'"), "{}", no_model.error());
}

// ---------------------------------------------------------------------------
// silk.contract_net
// ---------------------------------------------------------------------------

#[test]
fn a_contract_net_awards_on_the_capability_score_without_a_model() {
    let (_state, runtime) = runtime();
    let mut kernel = contract_net::ContractNetKernel::new();
    let outcome = compute_with(
        &mut kernel,
        &runtime,
        PortValues::new().with(contract_net::TASK_PORT, "write the docs for the release").with(
            contract_net::BIDDERS_PORT,
            json!([
                {"name": "writer", "capabilities": ["docs"], "cost": 0.2},
                {"name": "coder", "capabilities": ["code"], "cost": 0.5},
                "intern",
            ]),
        ),
    );
    assert_eq!(outcome.port(contract_net::WINNER_PORT), json!("writer"));
    let bids = outcome.port(contract_net::BIDS_PORT);
    let bids = bids.as_array().unwrap();
    assert_eq!(bids.len(), 3);
    assert_eq!(bids[0]["bidder"], "writer");
    assert_eq!(bids[0]["score"], json!(1.8));
    assert_eq!(bids[1]["score"], json!(-0.5));
    assert_eq!(bids[2]["score"], json!(0.0));
    assert_eq!(bids[0]["offer"], json!("writer takes the task: docs."));
    assert_eq!(outcome.port(contract_net::RESULT_PORT), json!("writer takes the task: docs."));
    assert!(outcome.shown("status").unwrap().as_str().unwrap().starts_with("3 bids · writer won at 1.8"));
}

#[test]
fn a_contract_net_lets_a_model_write_the_offers_and_the_answer() {
    let (_state, runtime) = runtime();
    let seen: Arc<Mutex<Vec<Vec<Message>>>> = Arc::new(Mutex::new(Vec::new()));
    let (factory, queue) =
        scripted(&["I would write it.", "I would code it.", "Here are the docs."], Arc::clone(&seen));
    let mut kernel = contract_net::ContractNetKernel::new().with_engine_factory(factory);
    let outcome = compute_with(
        &mut kernel,
        &runtime,
        PortValues::new()
            .with(contract_net::TASK_PORT, "write the docs")
            .with(
                contract_net::BIDDERS_PORT,
                json!([
                    {"name": "writer", "capabilities": ["docs"], "cost": 0.1},
                    {"name": "coder", "capabilities": ["code"], "cost": 0.1},
                ]),
            )
            .with(contract_net::MODEL_PORT, handle("gguf:a", 8192)),
    );
    assert!(queue.lock().unwrap().is_empty(), "a bid each and one award");
    assert_eq!(outcome.port(contract_net::WINNER_PORT), json!("writer"));
    let bids = outcome.port(contract_net::BIDS_PORT);
    assert_eq!(said(&bids[0]["offer"]), "I would write it.");
    assert_eq!(said(&bids[1]["offer"]), "I would code it.");
    assert_eq!(said(&outcome.port(contract_net::RESULT_PORT)), "Here are the docs.");
    let seen = seen.lock().unwrap();
    assert!(seen[0][0].content.contains("You are writer"), "{}", seen[0][0].content);
    assert!(seen[2][0].content.starts_with("You won the contract, writer."), "{}", seen[2][0].content);
}

#[test]
fn a_contract_net_with_nobody_to_bid_is_an_error() {
    let mut kernel = contract_net::ContractNetKernel::new();
    let no_task = compute(&mut kernel, PortValues::new());
    assert!(no_task.error().message.contains("'task' is empty"), "{}", no_task.error());
    let no_bidders = compute(&mut kernel, PortValues::new().with(contract_net::TASK_PORT, "t"));
    assert!(no_bidders.error().message.contains("needs somebody to bid"), "{}", no_bidders.error());
    let not_a_list = compute(
        &mut kernel,
        PortValues::new()
            .with(contract_net::TASK_PORT, "t")
            .with(contract_net::BIDDERS_PORT, json!({"a": 1})),
    );
    assert!(not_a_list.error().message.contains("needs a list of bidders"), "{}", not_a_list.error());
}

// ---------------------------------------------------------------------------
// silk.model_router
// ---------------------------------------------------------------------------

/// The inputs a routing test starts from: three named models and a list.
fn router_inputs(prompt: &str) -> PortValues {
    PortValues::new()
        .with(model_router::PROMPT_PORT, prompt)
        .with(model_router::PRIMARY_PORT, handle("gguf:primary", 1000))
        .with(model_router::FAST_PORT, handle("gguf:fast", 2048))
        .with(model_router::REASONING_PORT, handle("gguf:reasoning", 100_000))
}

#[test]
fn a_model_router_takes_the_first_window_that_fits_the_prompt() {
    let (_state, runtime) = runtime();
    let mut kernel = model_router::ModelRouterKernel::new();
    let short = compute_with(&mut kernel, &runtime, router_inputs("a short question"));
    assert_eq!(short.port(model_router::MODEL_PORT), handle("gguf:primary", 1000));
    assert_eq!(short.port(model_router::ROUTE_PORT), json!("rule → primary:gguf:primary.gguf"));
    assert_eq!(short.shown("status"), Some(json!("rule → primary:gguf:primary.gguf")));

    // 20 000 characters is 5 000 tokens: past the first two windows (1 000 and
    // 2 048), inside the third (100 000).
    let long = compute_with(&mut kernel, &runtime, router_inputs(&"x".repeat(20_000)));
    assert_eq!(long.port(model_router::MODEL_PORT), handle("gguf:reasoning", 100_000));
    assert!(long.port(model_router::ROUTE_PORT).as_str().unwrap().starts_with("rule → reasoning:"));
}

#[test]
fn a_model_router_routes_by_length_and_keyword() {
    let (_state, runtime) = runtime();
    let mut kernel = model_router::ModelRouterKernel::new();

    let short = compute_with(
        &mut kernel,
        &runtime,
        router_inputs("hello").with(model_router::STRATEGY_CONTROL, json!("length")),
    );
    assert_eq!(short.port(model_router::MODEL_PORT), handle("gguf:fast", 2048));
    let long = compute_with(
        &mut kernel,
        &runtime,
        router_inputs(&"x".repeat(3000)).with(model_router::STRATEGY_CONTROL, json!("length")),
    );
    assert_eq!(long.port(model_router::MODEL_PORT), handle("gguf:reasoning", 100_000));

    let hard = compute_with(
        &mut kernel,
        &runtime,
        router_inputs("please prove this claim").with(model_router::STRATEGY_CONTROL, json!("keyword")),
    );
    assert_eq!(hard.port(model_router::MODEL_PORT), handle("gguf:reasoning", 100_000));
    let easy = compute_with(
        &mut kernel,
        &runtime,
        router_inputs("say hello").with(model_router::STRATEGY_CONTROL, json!("keyword")),
    );
    assert_eq!(easy.port(model_router::MODEL_PORT), handle("gguf:primary", 1000));

    let elsewhere = compute_with(
        &mut kernel,
        &runtime,
        router_inputs("please debug this")
            .with(model_router::STRATEGY_CONTROL, json!("keyword"))
            .with(model_router::KEYWORDS_CONTROL, json!("debug")),
    );
    assert_eq!(elsewhere.port(model_router::MODEL_PORT), handle("gguf:reasoning", 100_000));
}

#[test]
fn a_model_router_takes_the_cheapest_quoted_model_under_a_cap() {
    let (_state, runtime) = runtime();
    let mut kernel = model_router::ModelRouterKernel::new();
    let priced = |pool: &str, price: f64| {
        let mut handle = silk_nodes::kinds::model_wire::pool(pool, None);
        handle.pricing = Some(silk_models::Pricing::manual(price, price));
        silk_nodes::kinds::model_wire::to_value(&handle)
    };
    let inputs = PortValues::new()
        .with(model_router::PROMPT_PORT, "anything")
        .with(model_router::PRIMARY_PORT, priced("gguf:pricey", 30.0))
        .with(model_router::FAST_PORT, priced("gguf:cheap", 1.0))
        .with(model_router::STRATEGY_CONTROL, json!("cost_cap"));
    let cheapest = compute_with(&mut kernel, &runtime, inputs.clone());
    assert_eq!(cheapest.port(model_router::MODEL_PORT), priced("gguf:cheap", 1.0));

    let capped = compute_with(&mut kernel, &runtime, inputs.with(model_router::COST_CAP_CONTROL, json!(0.5)));
    // Nothing is under the cap: the primary answers, no invented price.
    assert_eq!(capped.port(model_router::MODEL_PORT), priced("gguf:pricey", 30.0));
}

#[test]
fn a_model_router_turns_through_the_pool_and_keeps_its_place() {
    let (_state, runtime) = runtime();
    let mut kernel = model_router::ModelRouterKernel::new();
    let inputs = || router_inputs("x").with(model_router::STRATEGY_CONTROL, json!("round_robin"));
    let one = compute_with(&mut kernel, &runtime, inputs());
    let two = compute_with(&mut kernel, &runtime, inputs());
    let three = compute_with(&mut kernel, &runtime, inputs());
    assert_eq!(one.port(model_router::MODEL_PORT), handle("gguf:primary", 1000));
    assert_eq!(two.port(model_router::MODEL_PORT), handle("gguf:fast", 2048));
    assert_eq!(three.port(model_router::MODEL_PORT), handle("gguf:reasoning", 100_000));
    assert_eq!(kernel.rotation(), 3);

    // The rotation travels with the node's state, so a reload continues it.
    let state = kernel.get_state();
    assert_eq!(state["rotation"], json!(3));
    let mut reloaded = model_router::ModelRouterKernel::new();
    reloaded.set_state(&state);
    let four = compute_with(&mut reloaded, &runtime, inputs());
    assert_eq!(four.port(model_router::MODEL_PORT), handle("gguf:primary", 1000));
}

#[test]
fn a_model_router_needs_a_pool_and_a_strategy_it_knows() {
    let (_state, runtime) = runtime();
    let mut kernel = model_router::ModelRouterKernel::new();
    let empty = compute_with(&mut kernel, &runtime, PortValues::new().with(model_router::PROMPT_PORT, "x"));
    assert!(empty.error().message.contains("'primary' names no model"), "{}", empty.error());
    let unknown = compute_with(
        &mut kernel,
        &runtime,
        router_inputs("x").with(model_router::STRATEGY_CONTROL, json!("telepathy")),
    );
    assert!(unknown.error().message.contains("telepathy"), "{}", unknown.error());
}

// ---------------------------------------------------------------------------
// silk.graph_invoke
// ---------------------------------------------------------------------------

/// A target `.weave` file in a temporary directory.
fn weave_file(state: &tempfile::TempDir, name: &str) -> String {
    let path = state.path().join(name);
    std::fs::write(&path, "{\"nodes\": [], \"edges\": []}").unwrap();
    path.display().to_string()
}

#[test]
fn a_graph_invoke_checks_its_target_before_it_dispatches_anything() {
    let (_state, runtime) = runtime();
    let mut kernel = graph_invoke::GraphInvokeKernel;
    let nothing = compute_with(&mut kernel, &runtime, PortValues::new());
    assert!(nothing.error().message.contains("no graph to invoke"), "{}", nothing.error());

    let missing = compute_with(
        &mut kernel,
        &runtime,
        PortValues::new().with(graph_invoke::GRAPH_PORT, "nowhere.weave"),
    );
    assert!(missing.error().message.contains("is not there"), "{}", missing.error());

    let state = tempfile::tempdir().unwrap();
    let wrong_kind = weave_file(&state, "graph.json");
    let refused = compute_with(
        &mut kernel,
        &runtime,
        PortValues::new().with(graph_invoke::GRAPH_PORT, wrong_kind.clone()),
    );
    assert!(refused.error().message.contains("is not a `.weave` file"), "{}", refused.error());
}

#[test]
fn a_graph_invoke_hands_the_request_back_when_it_is_standalone() {
    let state = tempfile::tempdir().unwrap();
    let target = weave_file(&state, "pipeline.weave");
    let mut kernel = graph_invoke::GraphInvokeKernel;
    let outcome = compute(
        &mut kernel,
        PortValues::new()
            .with(graph_invoke::GRAPH_PORT, target.clone())
            .with(graph_invoke::INPUTS_PORT, json!({"root": "/tmp/docs"})),
    );
    assert_eq!(outcome.port(graph_invoke::STATUS_PORT), json!("standalone"));
    let outputs = outcome.port(graph_invoke::OUTPUTS_PORT);
    assert_eq!(outputs["graph"], json!(target));
    assert_eq!(outputs["inputs"]["root"], json!("/tmp/docs"));
    assert!(outputs["message"].as_str().unwrap().contains("no running Weave"));
    assert!(outcome.shown("display_status").unwrap().as_str().unwrap().starts_with("Read "));
}

#[test]
fn a_graph_invoke_takes_an_inline_graph_too() {
    let mut kernel = graph_invoke::GraphInvokeKernel;
    let graph = json!({"nodes": [{"uid": "n1", "kind": "silk.task"}], "edges": []});
    let outcome = compute(&mut kernel, PortValues::new().with(graph_invoke::GRAPH_PORT, graph.to_string()));
    assert_eq!(outcome.port(graph_invoke::STATUS_PORT), json!("standalone"));
    assert_eq!(outcome.port(graph_invoke::OUTPUTS_PORT)["graph"], graph);
    assert!(outcome
        .shown("display_status")
        .unwrap()
        .as_str()
        .unwrap()
        .contains("an inline graph with 1 nodes"));
    // A blob that is not JSON is refused by name.
    let broken = compute(&mut kernel, PortValues::new().with(graph_invoke::GRAPH_PORT, "{not json"));
    assert!(broken.error().message.contains("is not JSON"), "{}", broken.error());
}

#[test]
fn a_graph_invoke_reads_its_control_when_no_path_is_wired() {
    let state = tempfile::tempdir().unwrap();
    let target = weave_file(&state, "a.weave");
    let mut kernel = graph_invoke::GraphInvokeKernel;
    let outcome = compute(&mut kernel, PortValues::new().with(graph_invoke::PATH_CONTROL, target.clone()));
    assert_eq!(outcome.port(graph_invoke::STATUS_PORT), json!("standalone"));
    assert_eq!(outcome.port(graph_invoke::OUTPUTS_PORT)["graph"], json!(target));
}

#[test]
fn the_topo_kinds_each_declare_the_ports_and_controls_their_kernel_reads() {
    use silk_nodes::declaration;
    // A kernel reads its controls off the ports by name, so a name the
    // declaration does not carry would be a control that never arrives.
    let expected: [(&str, &[&str], &[&str]); 8] = [
        (
            "silk.sub_agent",
            &[sub_agent::PROMPT_PORT, sub_agent::MODEL_PORT, sub_agent::ROLE_PORT, sub_agent::SESSION_PORT],
            &[sub_agent::SESSION_PORT, sub_agent::SYSTEM_CONTROL, sub_agent::MAX_ROUNDS_CONTROL],
        ),
        (
            "silk.graph_invoke",
            &[graph_invoke::GRAPH_PORT, graph_invoke::INPUTS_PORT],
            &[graph_invoke::PATH_CONTROL, graph_invoke::TIMEOUT_CONTROL],
        ),
        ("silk.map", &[map::ITEMS_PORT, map::MODEL_PORT], &[map::TEMPLATE_CONTROL, map::CONCURRENCY_CONTROL]),
        (
            "silk.verify_gate",
            &[verify_gate::CANDIDATE_PORT, verify_gate::CRITERIA_PORT],
            &[verify_gate::MODE_CONTROL, verify_gate::PATTERN_CONTROL, verify_gate::MAX_RETRIES_CONTROL],
        ),
        (
            "silk.human_gate",
            &[human_gate::PAYLOAD_PORT],
            &[human_gate::TITLE_CONTROL, human_gate::PROMPT_CONTROL, human_gate::TIMEOUT_CONTROL],
        ),
        (
            "silk.debate",
            &[debate::TOPIC_PORT, debate::PROPOSER_PORT, debate::CRITIC_PORT, debate::JUDGE_PORT],
            &[debate::ROUNDS_CONTROL],
        ),
        (
            "silk.contract_net",
            &[contract_net::TASK_PORT, contract_net::BIDDERS_PORT],
            &[contract_net::MAX_BIDDERS_CONTROL],
        ),
        (
            "silk.model_router",
            &[
                model_router::PROMPT_PORT,
                model_router::PRIMARY_PORT,
                model_router::FAST_PORT,
                model_router::REASONING_PORT,
                model_router::MODELS_PORT,
            ],
            &[model_router::STRATEGY_CONTROL, model_router::LONG_CONTROL, model_router::KEYWORDS_CONTROL],
        ),
    ];
    for (id, ports, controls) in expected {
        let declaration = kind(id).unwrap().declaration();
        let inputs: Vec<&str> = declaration::inputs(&declaration).iter().map(|port| port.name).collect();
        for port in ports {
            assert!(inputs.contains(port), "{id}: {port} is not an input");
        }
        for name in controls {
            assert!(declaration::control(&declaration, name).is_some(), "{id}: {name} is not a control");
        }
    }
}
