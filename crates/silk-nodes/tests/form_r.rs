// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! M-S9b Wave 2's gate: the detached-run seam and the three form **R** kinds,
//! driven through a real `SilkRuntime` and a scripted engine.
//!
//! The unit tests in `kinds::{agent,orchestrator,prompt}` prove everything that
//! can be decided without one — the refusals, the roster, the depth clamp, the
//! payloads. What they cannot prove is the seam §15.3 describes: that a detached
//! run is **registered before it starts**, forwards its events, and calls
//! `finish` exactly once with the four things a host applies; that a token it
//! hands back can be cancelled; that the same loop answers a synchronous
//! `compute`; and that the runtime is empty again afterwards.
//!
//! So these tests build the runtime the app would build (on a temporary root,
//! environment-only, no `~/.weave/silk` and no network) and script the model with
//! `silk_core::fake::FakeEngine`, through
//! [`AgentKernel::with_engine_factory`](silk_nodes::kinds::agent::AgentKernel::with_engine_factory).
//! Nothing here makes a request.

use std::sync::Arc;
use std::time::Duration;

use serde_json::{json, Value};
use silk_core::fake::{FakeEngine, Reply};
use silk_core::Decision;
use silk_nodes::kernel::{ComputeOutcome, DetachedOutcome, NodeError, PortValues, SilkCx, SilkKernel};
use silk_nodes::kinds::agent::{AgentKernel, EngineFactory, OUTBOX_PORT, RESPONSE_PORT, STATUS_CONTROL};
use silk_nodes::kinds::orchestrator::OrchestratorKernel;
use silk_nodes::kinds::talk::TalkEdit;
use silk_nodes::kinds::{model_wire, prompt::PromptKernel};
use silk_nodes::sinks::{Frame, RecordingDetachedLive, RecordingSink};
use silk_runtime::{RuntimeConfig, SilkRuntime};
use silk_wire::ToolCall;

/// A Silk runtime on a temporary root; `environment_only` keeps it off
/// `~/.weave/silk` and off the network's defaults.
fn runtime() -> (tempfile::TempDir, Arc<SilkRuntime>) {
    let state = tempfile::tempdir().expect("a temporary root");
    let config = RuntimeConfig::at(state.path().join("silk")).environment_only();
    let runtime = SilkRuntime::builder().config(config).build().expect("a Silk runtime");
    (state, runtime)
}

/// A wired model handle: a pool nobody has to start, because the engine is faked.
fn model() -> Value {
    model_wire::to_value(&model_wire::pool("gguf:test", None))
}

/// An engine factory that answers from a script, one entry per request.
fn scripted(replies: impl IntoIterator<Item = Reply>) -> EngineFactory {
    let replies: Vec<Reply> = replies.into_iter().collect();
    Arc::new(move |_model, _session, _system| {
        let mut engine = FakeEngine::new(replies.clone());
        engine.prompt_tokens = Some(4);
        Ok(engine.boxed())
    })
}

/// The last status line a recording sink saw.
fn last_status(sink: &RecordingSink) -> String {
    sink.last_display(STATUS_CONTROL).and_then(|value| value.as_str().map(str::to_string)).unwrap_or_default()
}

/// One pulse, and the status line it left behind.
fn pulse(
    kernel: &mut AgentKernel,
    runtime: &Arc<SilkRuntime>,
    payload: Value,
) -> (silk_nodes::kernel::ActionOutcome, String) {
    let mut sink = RecordingSink::new();
    let outcome = {
        let mut cx = SilkCx::new(runtime, "uid-agent", &mut sink);
        kernel.on_pulse("run", &payload, &mut cx).expect("a pulse this kind reads")
    };
    (outcome, last_status(&sink))
}

fn agent_inputs(prompt: &str) -> PortValues {
    PortValues::new().with("model_obj", model()).with("user_prompt", prompt)
}

/// A current fork with two kept turns, an unchanged four-turn parent, and one
/// person pick. Returns the fork's id.
fn fork_and_pick(kernel: &mut AgentKernel, runtime: &Arc<SilkRuntime>) -> String {
    kernel.set_state(&json!({
        "conv_id": "main",
        "session_id": "session-0",
        "history": [
            {"id": "u1", "at": "2026-01-01T00:00:00Z", "role": "user", "content": "first"},
            {"id": "a1", "at": "2026-01-01T00:00:01Z", "role": "assistant", "content": "answer"},
            {"id": "u2", "at": "2026-01-01T00:00:02Z", "role": "user", "content": "second"},
            {"id": "a2", "at": "2026-01-01T00:00:03Z", "role": "assistant", "content": "later"}
        ]
    }));
    let mut sink = RecordingSink::new();
    let mut cx = SilkCx::new(runtime, "uid-agent", &mut sink);
    let draft = kernel.edit_talk(&TalkEdit::Fork { entry: "u2".to_string() }, &mut cx).expect("a fork");
    assert_eq!(draft.as_deref(), Some("second"));
    let talk = kernel.talk().expect("the agent's shared talk");
    let mut held = talk.lock().unwrap();
    held.picks.insert("effort".to_string(), "high".to_string());
    held.current().id.clone()
}

#[test]
fn a_detached_run_registers_streams_and_finishes_exactly_once() {
    let (state, runtime) = runtime();
    let live = RecordingDetachedLive::shared();
    let mut sink = RecordingSink::new();
    let mut kernel = AgentKernel::new().with_engine_factory(scripted([Reply::text("hello there")]));

    let token = {
        let mut cx = SilkCx::new(&runtime, "uid-agent", &mut sink).with_detached_live(live.clone());
        let outcome =
            kernel.compute_or_detach(&agent_inputs("say hello"), &mut cx).expect("a detached run starts");
        match outcome {
            ComputeOutcome::Detached { token } => token,
            ComputeOutcome::Done(outputs) => panic!("this run should have detached, got {outputs:?}"),
        }
    };
    assert!(token.starts_with("agent-"), "{token}");
    // Registered before it ran: the registry is what a stop goes through.
    assert!(runtime.runs.len() <= 1, "at most this one run");
    assert_eq!(kernel.active_run().map(|id| id.to_string()), Some(token.clone()));

    let outcome = live.wait_outcome(Duration::from_secs(30)).expect("the run finished");
    let DetachedOutcome::Complete { outputs, pulses, displays, state: saved } = outcome else {
        panic!("the run failed: {outcome:?}");
    };
    assert_eq!(outputs.get(RESPONSE_PORT), Some(&json!("hello there")));
    let outbox = outputs.get(OUTBOX_PORT).cloned().expect("an outbox");
    silk_nodes::validate("agent_message", &outbox).expect("a valid agent_message");
    assert_eq!(outbox["content"], "hello there");
    assert_eq!(outbox["kind"], "result");
    assert_eq!(outbox["artifacts"]["ending"], "final");
    // The `done` pulse, and the status line, are the host's to apply.
    assert_eq!(pulses, vec![("done".to_string(), json!(true))]);
    assert_eq!(displays.len(), 1);
    assert_eq!(displays[0].0, STATUS_CONTROL);
    assert_eq!(displays[0].1, json!("Done."));
    // The state a run hands back is the conversation it produced.
    let saved = saved.expect("the run's state");
    let history = saved["history"].as_array().expect("turns");
    assert!(history.len() >= 2, "the prompt and the answer: {saved}");
    assert_eq!(history[history.len() - 1]["role"], "assistant");
    // The stream: the answer's deltas on `response`, and a `chat` display.
    assert!(!live.streams(RESPONSE_PORT).is_empty(), "the response streamed");
    assert!(!live.displays("chat").is_empty(), "the transcript saw it too");
    assert!(!live.streams("events").is_empty(), "the run's events went somewhere");
    // And a node that has ended is idle again.
    assert!(runtime.runs.is_empty(), "the run left the registry: {:#?}", runtime.runs.snapshots());

    // The temp root outlives the runtime, so the shutdown report has somewhere to
    // be written; it is dropped after.
    let report = runtime.shutdown_blocking().expect("the teardown runs outside a runtime");
    assert!(report.unfinished().is_empty(), "{}", report.describe());
    drop(state);
}

#[test]
fn a_cancelled_token_stops_the_run_it_names() {
    let (state, runtime) = runtime();
    let live = RecordingDetachedLive::shared();
    let mut sink = RecordingSink::new();
    // A request that never ends: only a cancel can settle this run.
    let mut kernel = AgentKernel::new().with_engine_factory(scripted([Reply::Hang("waiting".into())]));
    let token = {
        let mut cx = SilkCx::new(&runtime, "uid-agent", &mut sink).with_detached_live(live.clone());
        match kernel.compute_or_detach(&agent_inputs("wait"), &mut cx).expect("a run starts") {
            ComputeOutcome::Detached { token } => token,
            ComputeOutcome::Done(_) => panic!("a hanging engine cannot answer synchronously"),
        }
    };
    // The run is live: `cancel_detached` is what a host calls when the node goes.
    {
        let mut cx = SilkCx::new(&runtime, "uid-agent", &mut sink);
        kernel.cancel_detached(&token, &mut cx);
    }
    assert!(kernel.active_run().is_none(), "the cancelled run is no longer the active one");
    let outcome = live.wait_outcome(Duration::from_secs(30)).expect("a cancelled run still finishes");
    // A cancel asks for a force stop **and** aborts, and those two cross: the loop
    // may honour the stop at its next token (a run that ended, reporting `stopped`)
    // or find itself cut first (a failure saying so). What must hold either way is
    // that the token settled exactly once instead of leaving the node hanging, and
    // that it says which of the two happened.
    match outcome {
        DetachedOutcome::Complete { ref outputs, ref displays, .. } => {
            assert_eq!(outputs.get("events").expect("events")["ending"], "stopped");
            assert_eq!(displays[0].1, json!("Stopped."));
        }
        DetachedOutcome::Failed { ref message } => {
            assert!(message.contains("the run failed"), "{message}");
        }
    }
    // Nothing is left behind for the teardown to wait on.
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    while !runtime.runs.is_empty() && std::time::Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(runtime.runs.is_empty(), "cancelled runs leave the registry: {:#?}", runtime.runs.snapshots());

    let report = runtime.shutdown_blocking().expect("the teardown runs outside a runtime");
    assert!(report.unfinished().is_empty(), "{}", report.describe());
    drop(state);
}

#[test]
fn the_synchronous_path_runs_the_same_loop_and_answers_with_outputs() {
    let (state, runtime) = runtime();
    let mut sink = RecordingSink::new();
    let mut kernel = AgentKernel::new().with_engine_factory(scripted([Reply::text("the answer")]));
    let outputs = {
        let mut cx = SilkCx::new(&runtime, "uid-agent", &mut sink);
        kernel.compute(&agent_inputs("ask something"), &mut cx).expect("a synchronous run answers")
    };
    assert_eq!(outputs.get(RESPONSE_PORT), Some(&json!("the answer")));
    let outbox = outputs.get(OUTBOX_PORT).cloned().expect("an outbox");
    silk_nodes::validate("agent_message", &outbox).expect("a valid agent_message");
    let events = outputs.get("events").cloned().expect("an events summary");
    assert_eq!(events["ending"], "final");
    assert!(events["summary"]["events"].as_u64().unwrap_or(0) > 0);
    // The frames reached the node's own sink, in order, and `done` pulsed.
    assert!(!sink.displays(STATUS_CONTROL).is_empty(), "the status line was shown");
    assert_eq!(
        sink.frames()
            .iter()
            .filter_map(|frame| match frame {
                Frame::Pulse { port, value } if port == "done" => Some(value.clone()),
                _ => None,
            })
            .collect::<Vec<_>>(),
        vec![json!(true)]
    );
    assert!(sink
        .frames()
        .iter()
        .any(|frame| matches!(frame, Frame::Stream { port, .. } if port == RESPONSE_PORT)));
    assert!(kernel.history().len() >= 2, "the conversation is kept: {:?}", kernel.history());
    assert_eq!(kernel.last_outcome(), Some("Done."));
    assert!(runtime.runs.is_empty());

    let report = runtime.shutdown_blocking().expect("the teardown runs outside a runtime");
    assert!(report.unfinished().is_empty(), "{}", report.describe());
    drop(state);
}

#[test]
fn a_sync_run_restores_the_conversation_it_saved() {
    let (state, runtime) = runtime();
    let mut kernel = AgentKernel::new().with_engine_factory(scripted([Reply::text("one")]));
    let mut sink = RecordingSink::new();
    {
        let mut cx = SilkCx::new(&runtime, "uid-agent", &mut sink);
        kernel.compute(&agent_inputs("first"), &mut cx).expect("the first run");
    }
    let saved = kernel.get_state();
    // A fresh node (a reopened graph) runs on what was saved.
    let mut reopened = AgentKernel::new().with_engine_factory(scripted([Reply::text("two")]));
    reopened.set_state(&saved);
    assert_eq!(reopened.conv_id(), kernel.conv_id(), "the conversation is the same one");
    assert_eq!(reopened.history().len(), kernel.history().len());
    {
        let mut cx = SilkCx::new(&runtime, "uid-agent", &mut sink);
        reopened.compute(&agent_inputs("second"), &mut cx).expect("the second run");
    }
    assert!(reopened.history().len() > kernel.history().len(), "the reopened history grew");

    let report = runtime.shutdown_blocking().expect("the teardown runs outside a runtime");
    assert!(report.unfinished().is_empty(), "{}", report.describe());
    drop(state);
}

#[test]
fn an_unreadable_budget_is_refused_before_a_run_is_registered() {
    let (state, runtime) = runtime();
    let mut sink = RecordingSink::new();
    let mut kernel = AgentKernel::new().with_engine_factory(scripted([Reply::text("never")]));
    let inputs = agent_inputs("hi").with("budget", "req=5");
    let error = {
        let mut cx = SilkCx::new(&runtime, "uid-agent", &mut sink);
        kernel.compute(&inputs, &mut cx).unwrap_err()
    };
    assert!(error.message.starts_with("'req' is not a limit name"), "{error}");
    assert!(runtime.runs.is_empty(), "nothing was started");
    assert!(runtime.runs.finished() == 0, "and nothing ran");
    assert_eq!(sink.last_display(STATUS_CONTROL), Some(&json!(format!("Cannot run: {}", error.message))));

    let report = runtime.shutdown_blocking().expect("the teardown runs outside a runtime");
    assert!(report.unfinished().is_empty(), "{}", report.describe());
    drop(state);
}

#[test]
fn the_outbox_answers_the_inbox_message_in_its_own_thread() {
    let (state, runtime) = runtime();
    let mut sink = RecordingSink::new();
    let mut kernel = AgentKernel::new().with_engine_factory(scripted([Reply::text("done it")]));
    let inputs = PortValues::new().with("model_obj", model()).with(
        "inbox",
        json!({"content": "please research", "sender": "planner", "id": "m1", "correlation_id": "c9"}),
    );
    let outputs = {
        let mut cx = SilkCx::new(&runtime, "uid-agent", &mut sink);
        kernel.compute(&inputs, &mut cx).expect("an inbox message is a prompt")
    };
    let outbox = outputs.get(OUTBOX_PORT).cloned().expect("an outbox");
    assert_eq!(outbox["correlation_id"], "c9");
    assert_eq!(outbox["parent_id"], "m1");
    assert_eq!(outbox["sender"], "agent");
    assert_eq!(outbox["recipient"], "planner");
    silk_nodes::validate("agent_message", &outbox).expect("a valid agent_message");

    let report = runtime.shutdown_blocking().expect("the teardown runs outside a runtime");
    assert!(report.unfinished().is_empty(), "{}", report.describe());
    drop(state);
}

#[test]
fn a_pulse_on_an_idle_node_asks_for_the_run_and_a_pulse_during_one_queues() {
    let (state, runtime) = runtime();
    let mut sink = RecordingSink::new();
    let mut kernel = AgentKernel::new().with_engine_factory(scripted([Reply::Hang("still going".into())]));
    {
        let mut cx = SilkCx::new(&runtime, "uid-agent", &mut sink);
        // A message with nothing running becomes the next run's prompt.
        let outcome = kernel.on_pulse("run", &json!("hello"), &mut cx).expect("a message pulse");
        assert_eq!(outcome, silk_nodes::kernel::ActionOutcome::Reevaluate);
        // A bare pulse too.
        let outcome = kernel.on_pulse("run", &json!(true), &mut cx).expect("a bare pulse");
        assert_eq!(outcome, silk_nodes::kernel::ActionOutcome::Reevaluate);
        // A pulse on a port this kind does not have does nothing.
        let outcome = kernel.on_pulse("nonsense", &json!(true), &mut cx).expect("another port");
        assert_eq!(outcome, silk_nodes::kernel::ActionOutcome::Continue);
    }

    // Now a live run, and the three things a person can do to it.
    let live = RecordingDetachedLive::shared();
    let mut kernel_run = AgentKernel::new().with_engine_factory(scripted([Reply::Hang("busy".into())]));
    let token = {
        let mut cx = SilkCx::new(&runtime, "uid-agent", &mut sink).with_detached_live(live.clone());
        match kernel_run.compute_or_detach(&agent_inputs("go"), &mut cx).expect("a run") {
            ComputeOutcome::Detached { token } => token,
            ComputeOutcome::Done(_) => panic!("a hanging engine cannot answer synchronously"),
        }
    };
    let common = silk_nodes::kernel::ActionOutcome::Continue;
    // Steer the live run.
    let (outcome, status) = pulse(&mut kernel_run, &runtime, json!({"text": "faster", "mode": "steer"}));
    assert_eq!(outcome, common);
    assert!(status.contains("faster"), "{status}");
    // Queue behind it.
    let (outcome, _status) = pulse(&mut kernel_run, &runtime, json!("later"));
    assert_eq!(outcome, common);
    // Clear during a run waits for it.
    let (outcome, status) = pulse(&mut kernel_run, &runtime, json!({"action": "clear"}));
    assert_eq!(outcome, common);
    assert!(kernel_run.is_clear_pending());
    assert!(status.starts_with("Clear queued"), "{status}");
    // Stop, then escalate: the press-twice the prompt offers.
    let (outcome, status) = pulse(&mut kernel_run, &runtime, json!({"action": "stop", "force": false}));
    assert_eq!(outcome, common);
    assert!(status.starts_with("Stopping after"), "{status}");
    let (outcome, status) = pulse(&mut kernel_run, &runtime, json!({"action": "stop", "force": true}));
    assert_eq!(outcome, common);
    assert!(status.starts_with("Cutting"), "{status}");
    // And the token still cancels it, so nothing is left running.
    {
        let mut sink = RecordingSink::new();
        let mut cx = SilkCx::new(&runtime, "uid-agent", &mut sink);
        kernel_run.cancel_detached(&token, &mut cx);
    }

    let _ = live.wait_outcome(Duration::from_secs(30));
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    while !runtime.runs.is_empty() && std::time::Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(runtime.runs.is_empty(), "{:#?}", runtime.runs.snapshots());

    let report = runtime.shutdown_blocking().expect("the teardown runs outside a runtime");
    assert!(report.unfinished().is_empty(), "{}", report.describe());
    drop(state);
}

#[test]
fn a_detached_run_that_cannot_even_resolve_an_engine_still_finishes() {
    let (state, runtime) = runtime();
    let live = RecordingDetachedLive::shared();
    let mut sink = RecordingSink::new();
    // An engine that refuses: the run must say so and settle, never hang.
    let factory: EngineFactory =
        Arc::new(|_model, _session, _system| Err("no llama-server is running as 'gguf:test'".to_string()));
    let mut kernel = AgentKernel::new().with_engine_factory(factory);
    {
        let mut cx = SilkCx::new(&runtime, "uid-agent", &mut sink).with_detached_live(live.clone());
        let outcome = kernel.compute_or_detach(&agent_inputs("go"), &mut cx).expect("a token");
        assert!(matches!(outcome, ComputeOutcome::Detached { .. }));
    }
    let outcome = live.wait_outcome(Duration::from_secs(30)).expect("a run that cannot start still ends");
    let DetachedOutcome::Failed { message } = outcome else {
        panic!("a refusal is a failure: {outcome:?}");
    };
    assert!(message.contains("no llama-server is running"), "{message}");
    assert!(!live.displays(STATUS_CONTROL).is_empty(), "the reason was shown");

    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    while !runtime.runs.is_empty() && std::time::Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    let report = runtime.shutdown_blocking().expect("the teardown runs outside a runtime");
    assert!(report.unfinished().is_empty(), "{}", report.describe());
    drop(state);
}

#[test]
fn the_orchestrator_runs_its_agents_loop_with_a_roster_mounted() {
    let (state, runtime) = runtime();
    let mut sink = RecordingSink::new();
    let mut kernel =
        OrchestratorKernel::new().with_engine_factory(scripted([Reply::text("delegated answer")]));
    // The mount happens before the run, so the roster's tools are on the box the
    // loop got. A fake engine never calls them: what this proves is that mounting
    // does not disturb the run, and that the roster was read.
    let roster = json!([{
        "name": "researcher",
        "description": "looks things up",
        "role": {"name": "researcher"},
        "model": model(),
        "toolset": null,
        "usage_limits": null,
    }]);
    let inputs = PortValues::new()
        .with("model_obj", model())
        .with("user_prompt", "plan something")
        .with("workers", roster)
        .with("max_depth", 3);
    let outputs = {
        let mut cx = SilkCx::new(&runtime, "uid-orch", &mut sink);
        kernel.compute(&inputs, &mut cx).expect("an orchestrator runs its agent loop")
    };
    assert_eq!(outputs.get(RESPONSE_PORT), Some(&json!("delegated answer")));
    assert!(kernel.agent().shared_limits().is_some(), "the fan-out has one ceiling");
    // The roster it delegated with is the roster on the port.
    let workers = silk_nodes::kinds::orchestrator::workers_of(&inputs).expect("a roster");
    assert_eq!(workers.len(), 1);
    assert_eq!(workers[0].name, "researcher");

    let report = runtime.shutdown_blocking().expect("the teardown runs outside a runtime");
    assert!(report.unfinished().is_empty(), "{}", report.describe());
    drop(state);
}

#[test]
fn the_prompt_sends_stops_and_clears_on_one_wire() {
    let mut kernel = PromptKernel::new();
    let mut sink = RecordingSink::new();
    {
        let mut cx = SilkCx::detached("uid-prompt", &mut sink);
        // A prompt's `prompt` output is what compute answers, and its `chat`
        // output is what the agent's `run` reads: the two halves of row 4.
        kernel.set_draft("what is silk?");
        assert_eq!(
            kernel.on_action("btn_send", &mut cx).unwrap(),
            silk_nodes::kernel::ActionOutcome::Reevaluate
        );
        kernel.on_action("btn_stop", &mut cx).unwrap();
        kernel.on_action("btn_new", &mut cx).unwrap();
        let outputs = kernel.compute(&PortValues::new(), &mut cx).unwrap();
        assert_eq!(outputs.get("prompt"), Some(&json!("what is silk?")));
    }
    let pulses: Vec<Value> = sink
        .frames()
        .iter()
        .filter_map(|frame| match frame {
            Frame::Pulse { port, value } if port == "chat" => Some(value.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(
        pulses,
        vec![json!("what is silk?"), json!({"action": "stop", "force": false}), json!({"action": "clear"}),]
    );
    // The agent reads exactly those payloads: the wire agrees end to end.
    let mut agent = AgentKernel::new();
    let mut agent_sink = RecordingSink::new();
    let mut cx = SilkCx::detached("uid-agent", &mut agent_sink);
    assert_eq!(
        agent.on_pulse("run", &pulses[0], &mut cx).unwrap(),
        silk_nodes::kernel::ActionOutcome::Reevaluate,
        "a queued message starts the next run"
    );
    assert_eq!(
        agent.on_pulse("run", &pulses[1], &mut cx).unwrap(),
        silk_nodes::kernel::ActionOutcome::Continue,
        "a stop does not"
    );
    assert_eq!(
        agent.on_pulse("run", &pulses[2], &mut cx).unwrap(),
        silk_nodes::kernel::ActionOutcome::Continue,
        "and neither does a clear"
    );
    assert_eq!(
        agent.on_pulse("run", &json!({"text": 7}), &mut cx).unwrap_err(),
        NodeError::new("a message's 'text' must be text, got an integer")
    );
}

/// A run nobody blocks on asks the runtime's open decisions about a write, and
/// goes on with the answer it gets.
#[test]
fn a_detached_run_asks_before_it_writes_and_takes_the_answer() {
    for (decision, written) in [(Decision::AllowOnce, true), (Decision::deny("not now"), false)] {
        let (state, runtime) = runtime();
        let project = tempfile::tempdir().expect("a project folder");
        let root = project.path().display().to_string();
        let write = ToolCall {
            call_id: "c1".into(),
            tool_name: "write_file".into(),
            tool_args: json!({"path": "NOTES.md", "content": "hello"}).as_object().unwrap().clone(),
        };
        let live = RecordingDetachedLive::shared();
        let mut sink = RecordingSink::new();
        let mut kernel =
            AgentKernel::new().with_engine_factory(Arc::new(move |_model, _session, _system| {
                let mut engine =
                    FakeEngine::new([Reply::Native("saving".into(), vec![write.clone()]), Reply::text("ok")]);
                engine.native = true;
                Ok(engine.boxed())
            }));
        let inputs = agent_inputs("save it")
            .with("toolset", json!({"recipe": [], "roots": [root], "selection": ["write_file"]}))
            .with(
                "permissions",
                json!({"root": root, "roots": [root], "entries": [{"path": root, "mode": "read_write"}]}),
            )
            .with("transcript_ledger", false);
        {
            let mut cx = SilkCx::new(&runtime, "uid-agent", &mut sink).with_detached_live(live.clone());
            kernel.compute_or_detach(&inputs, &mut cx).expect("a run starts");
        }
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        while runtime.decisions.is_empty() && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        let asked = runtime.decisions.list();
        assert_eq!(asked.len(), 1, "one question for one write: {asked:?}");
        assert_eq!(asked[0].tool, "write_file");
        assert!(!project.path().join("NOTES.md").exists(), "nothing is written before the answer");
        assert!(runtime.decisions.answer(&asked[0].id, decision));

        live.wait_outcome(Duration::from_secs(30)).expect("the run finished");
        assert_eq!(project.path().join("NOTES.md").exists(), written);
        runtime.shutdown_blocking().expect("the teardown runs outside a runtime");
        drop(state);
    }
}

/// A run that waits at its start until the sender says go.
fn gated(replies: Vec<Reply>) -> (EngineFactory, std::sync::mpsc::Sender<()>) {
    let (go, wait) = std::sync::mpsc::channel::<()>();
    let wait = std::sync::Mutex::new(wait);
    let factory: EngineFactory = Arc::new(move |_model, _session, _system| {
        let _ = wait.lock().unwrap().recv_timeout(Duration::from_secs(20));
        let mut engine = FakeEngine::new(replies.clone());
        engine.prompt_tokens = Some(4);
        Ok(engine.boxed())
    });
    (factory, go)
}

/// What the person said, in order, as a finished run's state keeps it.
fn said(state: &Value) -> Vec<String> {
    let turns = state["history"].as_array().cloned().unwrap_or_default();
    let users = turns.iter().filter(|turn| turn["role"] == "user");
    users.map(|turn| turn["content"].as_str().unwrap_or_default().to_string()).collect()
}

#[test]
fn a_message_queued_during_a_run_is_answered_before_it_ends() {
    let (_state, runtime) = runtime();
    let live = RecordingDetachedLive::shared();
    let mut sink = RecordingSink::new();
    let (factory, go) = gated(vec![Reply::Text("one".into()), Reply::Text("two".into())]);
    let mut kernel = AgentKernel::new().with_engine_factory(factory);
    {
        let mut cx = SilkCx::new(&runtime, "uid-agent", &mut sink).with_detached_live(live.clone());
        kernel.compute_or_detach(&agent_inputs("own prompt"), &mut cx).expect("a run");
    }
    let (outcome, _) = pulse(&mut kernel, &runtime, json!("my question"));
    assert_eq!(outcome, silk_nodes::kernel::ActionOutcome::Continue);
    go.send(()).unwrap();

    let outcome = live.wait_outcome(Duration::from_secs(30)).expect("the run ends");
    let DetachedOutcome::Complete { outputs, state, .. } = outcome else { panic!("{outcome:?}") };
    let state = state.expect("the conversation");
    assert_eq!(said(&state), ["own prompt", "my question"]);
    assert!(state.get("pending_prompt").is_none(), "{state}");
    assert_eq!(outputs.to_value()["response"], "two", "the answer is the one to the last message");
    let _ = runtime.shutdown_blocking();
}

#[test]
fn a_message_behind_a_stopped_run_waits_for_the_next_one() {
    let (_state, runtime) = runtime();
    let live = RecordingDetachedLive::shared();
    let mut sink = RecordingSink::new();
    let (factory, go) = gated(vec![Reply::Hang("busy".into())]);
    let mut kernel = AgentKernel::new().with_engine_factory(factory);
    {
        let mut cx = SilkCx::new(&runtime, "uid-agent", &mut sink).with_detached_live(live.clone());
        kernel.compute_or_detach(&agent_inputs("own prompt"), &mut cx).expect("a run");
    }
    pulse(&mut kernel, &runtime, json!("later"));
    go.send(()).unwrap();
    std::thread::sleep(Duration::from_millis(200));
    pulse(&mut kernel, &runtime, json!({"action": "stop", "force": true}));

    let outcome = live.wait_outcome(Duration::from_secs(30)).expect("the run ends");
    let DetachedOutcome::Complete { state, .. } = outcome else { panic!("{outcome:?}") };
    let state = state.expect("the conversation");
    assert_eq!(said(&state), ["own prompt"]);
    assert_eq!(state["pending_prompt"], "later");
    // The next message joins it instead of replacing it.
    kernel.set_state(&state);
    pulse(&mut kernel, &runtime, json!("and this"));
    assert_eq!(kernel.get_state()["pending_prompt"], "later\n\nand this");
    let _ = runtime.shutdown_blocking();
}

#[test]
fn a_finished_detached_run_preserves_branches_picks_ids_and_times() {
    let (_state, runtime) = runtime();
    let live = RecordingDetachedLive::shared();
    let mut sink = RecordingSink::new();
    let mut kernel = AgentKernel::new().with_engine_factory(scripted([Reply::text("new answer")]));
    let fork = fork_and_pick(&mut kernel, &runtime);
    {
        let mut cx = SilkCx::new(&runtime, "uid-agent", &mut sink).with_detached_live(live.clone());
        kernel.compute_or_detach(&agent_inputs("third"), &mut cx).expect("a detached run");
    }

    let outcome = live.wait_outcome(Duration::from_secs(30)).expect("the run ends");
    let DetachedOutcome::Complete { state, .. } = outcome else { panic!("{outcome:?}") };
    let saved = state.expect("the finished shared state");
    assert_eq!(saved["conv_id"], json!(fork));
    assert_eq!(saved["picks"]["effort"], "high");
    assert_eq!(saved["model"], "fake");
    assert!(saved["usage"]["used"].as_u64().unwrap_or(0) > 0, "{saved}");
    let branches = saved["branches"].as_array().expect("the other branch");
    assert_eq!(branches.len(), 1);
    assert_eq!(branches[0]["id"], "main");
    assert_eq!(branches[0]["turns"].as_array().unwrap().len(), 4, "the parent is unchanged");
    let history = saved["history"].as_array().expect("the current turns");
    assert_eq!(history.len(), 4, "two kept turns and this run's pair");
    assert_eq!(history[0]["id"], "u1");
    assert_eq!(history[0]["at"], "2026-01-01T00:00:00Z");
    assert!(history.iter().all(|turn| turn["id"].as_str().is_some_and(|id| !id.is_empty())));
    assert!(history.iter().all(|turn| turn["at"].as_str().is_some_and(|at| !at.is_empty())));
    let ids: std::collections::BTreeSet<&str> =
        history.iter().filter_map(|turn| turn["id"].as_str()).collect();
    assert_eq!(ids.len(), history.len(), "every turn has its own id");

    let mut reopened = AgentKernel::new();
    reopened.set_state(&saved);
    assert_eq!(reopened.get_state(), saved, "the finished state survives a host round trip");
    let _ = runtime.shutdown_blocking();
}

#[test]
fn clear_before_a_detached_run_ends_clears_only_the_current_branch() {
    let (_state, runtime) = runtime();
    let live = RecordingDetachedLive::shared();
    let mut sink = RecordingSink::new();
    let mut kernel = AgentKernel::new().with_engine_factory(scripted([Reply::Hang("busy".into())]));
    let fork = fork_and_pick(&mut kernel, &runtime);
    {
        let mut cx = SilkCx::new(&runtime, "uid-agent", &mut sink).with_detached_live(live.clone());
        kernel.compute_or_detach(&agent_inputs("third"), &mut cx).expect("a detached run");
    }
    pulse(&mut kernel, &runtime, json!({"action": "clear"}));
    assert!(kernel.is_clear_pending());
    pulse(&mut kernel, &runtime, json!({"action": "stop", "force": true}));

    let outcome = live.wait_outcome(Duration::from_secs(30)).expect("the run ends");
    let DetachedOutcome::Complete { state, .. } = outcome else { panic!("{outcome:?}") };
    let saved = state.expect("the cleared shared state");
    assert_ne!(saved["conv_id"].as_str(), Some(fork.as_str()));
    assert_eq!(saved["parent"], Value::Null);
    assert_eq!(saved["history"], json!([]));
    assert_eq!(saved["picks"]["effort"], "high");
    let branches = saved["branches"].as_array().expect("the other branch");
    assert_eq!(branches.len(), 1);
    assert_eq!(branches[0]["id"], "main");
    assert_eq!(branches[0]["turns"].as_array().unwrap().len(), 4);
    let _ = runtime.shutdown_blocking();
}

#[test]
fn clear_during_a_failed_detached_run_does_not_clear_the_next_run() {
    let (_state, runtime) = runtime();
    let live = RecordingDetachedLive::shared();
    let mut sink = RecordingSink::new();
    let (go, wait) = std::sync::mpsc::channel::<()>();
    let wait = std::sync::Mutex::new(wait);
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let factory_calls = calls.clone();
    let factory: EngineFactory = Arc::new(move |_model, _session, _system| {
        if factory_calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst) == 0 {
            let _ = wait.lock().unwrap().recv_timeout(Duration::from_secs(20));
            return Err("the first engine did not resolve".to_string());
        }
        let mut engine = FakeEngine::new([Reply::text("recovered")]);
        engine.prompt_tokens = Some(4);
        Ok(engine.boxed())
    });
    let mut kernel = AgentKernel::new().with_engine_factory(factory);
    kernel.set_state(&json!({
        "conv_id": "old",
        "session_id": "session-old",
        "history": [
            {"role": "user", "content": "before"},
            {"role": "assistant", "content": "old answer"}
        ]
    }));
    {
        let mut cx = SilkCx::new(&runtime, "uid-agent", &mut sink).with_detached_live(live.clone());
        kernel.compute_or_detach(&agent_inputs("first"), &mut cx).expect("a detached run");
    }
    pulse(&mut kernel, &runtime, json!({"action": "clear"}));
    assert!(kernel.is_clear_pending());
    go.send(()).unwrap();

    let outcome = live.wait_outcome(Duration::from_secs(30)).expect("the failed run ends");
    assert!(matches!(outcome, DetachedOutcome::Failed { .. }), "{outcome:?}");
    assert!(!kernel.is_clear_pending(), "the failure consumes Clear");
    assert!(kernel.history().is_empty(), "Clear still wins over the failed run");
    assert_ne!(kernel.conv_id(), "old");

    let outputs = {
        let mut cx = SilkCx::new(&runtime, "uid-agent", &mut sink);
        kernel.compute(&agent_inputs("next"), &mut cx).expect("the next run succeeds")
    };
    assert_eq!(outputs.get(RESPONSE_PORT), Some(&json!("recovered")));
    let history = kernel.history();
    assert!(history.iter().any(|turn| turn["role"] == "user" && turn["content"] == "next"));
    assert!(
        history.iter().any(|turn| {
            turn["role"] == "assistant"
                && turn["content"].as_str().is_some_and(|text| text.trim() == "recovered")
        }),
        "{history:?}"
    );
    assert!(!kernel.is_clear_pending());
    let _ = runtime.shutdown_blocking();
}
