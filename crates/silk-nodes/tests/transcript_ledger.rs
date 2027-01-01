// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The transcript ledger on `silk.agent` and `silk.orchestrator` (§7.4, §15.4,
//! T11): the turns a run keeps in `<sandbox_root>/.silk/session.okf`.
//!
//! The unit tests in `kinds::agent` prove the half that needs no runtime — the
//! toggle's default, the root a run would write to, what Clear does to the
//! cursor. What they cannot prove is the session database: that a wired root really gets a
//! transcript, that the second run appends instead of repeating, that a reload
//! continues the same conversation at the same offset, and that a `.silk/` which
//! cannot be written costs the record and not the answer.
//!
//! So these build the runtime the app would build (on a temporary root,
//! environment-only, no `~/.weave/silk` and no network), script the model with
//! `silk_core::fake::FakeEngine`, and read the ledger back through the same
//! `silk-ledger` call a viewer would use ([`TranscriptLedger::build_context`]) —
//! never through a second handle of the test's own, which D62 exists to stop.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use silk_okf::DaemonOptions;

use serde_json::{json, Value};
use silk_core::fake::{FakeEngine, Reply};
use silk_ledger::registry::LedgerKind;
use silk_ledger::transcript::{Links, TranscriptLedger};
use silk_nodes::kernel::{ComputeOutcome, DetachedOutcome, PortValues, SilkCx, SilkKernel};
use silk_nodes::kinds::agent::{
    AgentKernel, EngineFactory, RESPONSE_PORT, STATUS_CONTROL, TRANSCRIPT_LEDGER_CONTROL,
};
use silk_nodes::kinds::model_wire;
use silk_nodes::kinds::orchestrator::OrchestratorKernel;
use silk_nodes::kinds::talk::TalkEdit;
use silk_nodes::sinks::{Frame, RecordingDetachedLive, RecordingSink};
use silk_runtime::{RuntimeConfig, SilkRuntime};

/// A Silk runtime on a temporary root; `environment_only` keeps it off
/// `~/.weave/silk` and off the network's defaults.
fn runtime() -> (tempfile::TempDir, Arc<SilkRuntime>) {
    let state = tempfile::tempdir().expect("a temporary root");
    let config = RuntimeConfig::at(state.path().join("silk"))
        .environment_only()
        .with_ledger_daemon(DaemonOptions { idle_exit: Duration::from_secs(1), ..Default::default() });
    let runtime = SilkRuntime::builder().config(config).build().expect("a Silk runtime");
    (state, runtime)
}

/// A wired model handle: a pool nobody has to start, because the engine is faked.
fn model() -> Value {
    model_wire::to_value(&model_wire::pool("gguf:test", None))
}

/// An engine factory that answers from a script, one entry per request.
///
/// The queue is the *test's*, not each engine's: two runs of one kernel are the
/// second and third request, not the first one twice, which is what makes the
/// second run's answer tell the runs apart.
fn scripted(replies: impl IntoIterator<Item = Reply>) -> EngineFactory {
    let queue: Arc<std::sync::Mutex<std::collections::VecDeque<Reply>>> =
        Arc::new(std::sync::Mutex::new(replies.into_iter().collect()));
    Arc::new(move |_model, _session, _system| {
        let next = queue.lock().unwrap_or_else(|error| error.into_inner()).pop_front();
        let mut engine = FakeEngine::new(next);
        engine.prompt_tokens = Some(4);
        Ok(engine.boxed())
    })
}

/// A toolset that names *root* and ticks no tools: the roots are what the
/// transcript ledger reads, and an empty selection builds no sandbox.
fn toolset(root: &Path) -> Value {
    json!({"recipe": {}, "roots": [root.display().to_string()]})
}

/// One agent evaluation's ports: a model, a prompt, and — when a root is wired —
/// the toolset that names it.
fn agent_inputs(root: Option<&Path>) -> PortValues {
    let mut inputs = PortValues::new().with("model_obj", model()).with("user_prompt", "ask something");
    if let Some(root) = root {
        inputs = inputs.with("toolset", toolset(root));
    }
    inputs
}

/// The same ports, with the ledger's toggle set to *toggle*.
fn toggled(root: Option<&Path>, toggle: Value) -> PortValues {
    agent_inputs(root).with(TRANSCRIPT_LEDGER_CONTROL, toggle)
}

/// `<root>/.silk`.
fn state_dir(root: &Path) -> PathBuf {
    root.join(".silk")
}

/// What a directory holds, in name order — the "nothing was written" check.
fn entries(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap_or_else(|error| panic!("{}: {error}", dir.display()))
        .map(|entry| entry.expect("an entry").file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

/// The turns *conv* holds in *root*'s transcript ledger, read the way a viewer
/// reads them: through the process's one registry (D62).
fn context(runtime: &Arc<SilkRuntime>, root: &Path, conv: &str) -> Vec<Value> {
    runtime.handle().block_on(async {
        let ledger = TranscriptLedger::open_at(&runtime.ledgers, LedgerKind::Transcript.path_in(root))
            .await
            .expect("a transcript ledger");
        ledger
            .build_context(conv, None)
            .await
            .expect("the conversation's turns")
            .into_iter()
            .map(Value::Object)
            .collect()
    })
}

/// A turn's text, trimmed: the fake engine streams each word with a trailing
/// space, as a real one does, so an answer's last word keeps it.
fn text_of(turn: &Value) -> &str {
    turn["content"].as_str().unwrap_or_default().trim()
}

/// The roles of a turn list, oldest first: `["user", "assistant", …]`.
fn roles(turns: impl AsRef<[Value]>) -> Vec<String> {
    turns.as_ref().iter().map(|turn| turn["role"].as_str().unwrap_or_default().to_string()).collect()
}

/// The ledger keeps a new row's id beside the payload, while the node keeps it
/// on the turn. Compare the messages without that one piece of row metadata;
/// roles, content, tool calls and timestamps still have to match exactly.
fn without_row_ids(turns: impl AsRef<[Value]>) -> Vec<Value> {
    turns
        .as_ref()
        .iter()
        .map(|turn| {
            let mut turn = turn.clone();
            if let Some(fields) = turn.as_object_mut() {
                fields.remove("id");
            }
            turn
        })
        .collect()
}

/// The last status line a recording sink saw.
fn last_status(sink: &RecordingSink) -> String {
    sink.last_display(STATUS_CONTROL).and_then(|value| value.as_str().map(str::to_string)).unwrap_or_default()
}

/// The `transcript_ledger_failed` notes a sink was streamed on `events`.
fn ledger_notes(sink: &RecordingSink) -> Vec<String> {
    sink.frames()
        .iter()
        .filter_map(|frame| match frame {
            Frame::Stream { port, value }
                if port == "events" && value["type"] == "transcript_ledger_failed" =>
            {
                Some(value["message"].as_str().unwrap_or_default().to_string())
            }
            _ => None,
        })
        .collect()
}

/// One synchronous run, and the outputs it answered with.
fn run_sync(
    kernel: &mut dyn SilkKernel,
    runtime: &Arc<SilkRuntime>,
    inputs: &PortValues,
    sink: &mut RecordingSink,
) -> Value {
    let mut cx = SilkCx::new(runtime, "uid-agent", sink);
    let outputs = kernel.compute(inputs, &mut cx).expect("a synchronous run answers");
    outputs.get(RESPONSE_PORT).cloned().unwrap_or(Value::Null)
}

fn edit(kernel: &mut AgentKernel, runtime: &Arc<SilkRuntime>, edit: TalkEdit) -> Option<String> {
    let mut sink = RecordingSink::new();
    let mut cx = SilkCx::new(runtime, "uid-agent", &mut sink);
    kernel.edit_talk(&edit, &mut cx).expect("the conversation edit")
}

#[test]
fn a_scratch_agent_stays_in_memory() {
    let (state, runtime) = runtime();
    let project = tempfile::tempdir().expect("a temporary project");
    let before = entries(project.path());
    let mut sink = RecordingSink::new();
    let mut kernel = AgentKernel::new().with_engine_factory(scripted([Reply::text("the answer")]));

    // The toggle is on by default; with no root wired there is nowhere to write,
    // so the run is the pure in-memory one it has always been.
    let answer = run_sync(&mut kernel, &runtime, &agent_inputs(None), &mut sink);
    assert_eq!(answer, json!("the answer"));
    assert_eq!(kernel.history().len(), 2, "the conversation is kept in memory");
    assert_eq!(kernel.ledger_conv_id(), None, "no conversation was opened");
    assert_eq!(kernel.persisted_turns(), 0);
    assert_eq!(kernel.state_value()["ledger_conv_id"], Value::Null);
    assert_eq!(kernel.state_value()["ledger_root"], Value::Null);
    assert_eq!(entries(project.path()), before, "a scratch run writes nothing at all");
    assert!(ledger_notes(&sink).is_empty(), "nothing failed: there was nothing to do");

    let report = runtime.shutdown_blocking().expect("the teardown runs outside a runtime");
    assert!(report.unfinished().is_empty(), "{}", report.describe());
    drop(state);
}

#[test]
fn the_toggle_turns_the_ledger_off_with_a_root_wired() {
    let (state, runtime) = runtime();
    let project = tempfile::tempdir().expect("a temporary project");
    let before = entries(project.path());
    let mut sink = RecordingSink::new();
    let mut kernel = AgentKernel::new().with_engine_factory(scripted([Reply::text("the answer")]));

    let answer = run_sync(&mut kernel, &runtime, &toggled(Some(project.path()), json!(false)), &mut sink);
    assert_eq!(answer, json!("the answer"));
    assert_eq!(kernel.history().len(), 2);
    assert_eq!(kernel.ledger_conv_id(), None, "the opt-out opens nothing");
    assert!(!state_dir(project.path()).exists(), "no .silk/ at all");
    assert_eq!(entries(project.path()), before, "an opted-out run writes nothing");

    let report = runtime.shutdown_blocking().expect("the teardown runs outside a runtime");
    assert!(report.unfinished().is_empty(), "{}", report.describe());
    drop(state);
}

#[test]
fn a_wired_root_gets_the_turns_lazily_and_only_once() {
    let (state, runtime) = runtime();
    let project = tempfile::tempdir().expect("a temporary project");
    let root = project.path();
    let mut sink = RecordingSink::new();
    let mut kernel = AgentKernel::new()
        .with_engine_factory(scripted([Reply::text("the first answer"), Reply::text("the second answer")]));

    // Lazy: a node that was merely instantiated and prepared writes nothing.
    let prepared = kernel.prepare(&agent_inputs(Some(root))).expect("a wired root prepares");
    assert!(prepared.transcript_ledger, "on by default");
    assert_eq!(prepared.ledger_root().as_deref(), Some(root));
    assert!(!state_dir(root).exists(), "prepare() creates no .silk/");

    // The first run creates the folder, the ignore file and the file.
    let answer = run_sync(&mut kernel, &runtime, &agent_inputs(Some(root)), &mut sink);
    assert_eq!(answer, json!("the first answer"));
    assert!(state_dir(root).is_dir(), "the first write creates .silk/");
    assert!(
        state_dir(root).join("session.okf").is_file(),
        "and the transcript itself: {:?}",
        entries(&state_dir(root))
    );
    assert_eq!(
        std::fs::read_to_string(state_dir(root).join(".gitignore")).expect("the ignore file"),
        "*\n",
        "a project's git must not commit a conversation"
    );
    let first = kernel.ledger_conv_id().expect("the first run opened a conversation").to_string();
    assert_eq!(kernel.persisted_turns(), kernel.history().len(), "every turn is in the file");
    assert_eq!(roles(kernel.history()), ["user", "assistant"]);
    let stored = context(&runtime, root, &first);
    assert_eq!(stored, without_row_ids(kernel.history()), "the file reads back as the turns the loop kept");
    assert_eq!(text_of(&stored[0]), "ask something");
    assert_eq!(text_of(&stored[1]), "the first answer");

    // The second run appends the two new turns to the same conversation: no
    // duplicate of the first pair, and one conversation id.
    let answer = run_sync(&mut kernel, &runtime, &agent_inputs(Some(root)), &mut sink);
    assert_eq!(answer, json!("the second answer"));
    assert_eq!(kernel.ledger_conv_id().as_deref(), Some(first.as_str()), "the same conversation");
    assert_eq!(kernel.persisted_turns(), kernel.history().len());
    assert_eq!(roles(kernel.history()), ["user", "assistant", "user", "assistant"]);
    let stored = context(&runtime, root, &first);
    assert_eq!(stored.len(), 4, "four turns, not six: {stored:?}");
    assert_eq!(stored, without_row_ids(kernel.history()));
    assert_eq!(text_of(&stored[3]), "the second answer");

    let report = runtime.shutdown_blocking().expect("the teardown runs outside a runtime");
    assert!(report.unfinished().is_empty(), "{}", report.describe());
    drop(state);
}

#[test]
fn a_picture_is_kept_beside_the_turns_that_refer_to_it() {
    let (_state, runtime) = runtime();
    let project = tempfile::tempdir().expect("a temporary project");
    // A picture of its own size, so no other test has it in memory.
    let mut bytes = silk_core::pictures::ONE_PIXEL.to_vec();
    bytes.extend(vec![7u8; 2 * 1024 * 1024]);
    let picture = silk_core::pictures::put("cat.png", &bytes).expect("a picture");
    let asked = format!("What is this?\n\n{}", picture.reference());
    let inputs = agent_inputs(Some(project.path())).with("user_prompt", asked.clone());

    let mut sink = RecordingSink::new();
    let mut kernel = AgentKernel::new().with_engine_factory(scripted([Reply::text("a cat")]));
    run_sync(&mut kernel, &runtime, &inputs, &mut sink);
    assert_eq!(ledger_notes(&sink), Vec::<String>::new());

    let state = kernel.get_state();
    let conv = state["ledger_conv_id"].as_str().expect("a conversation").to_string();
    let turns = context(&runtime, project.path(), &conv);
    assert_eq!(text_of(&turns[0]), asked);
    assert_eq!(turns[0]["pictures"], json!([picture.reference()]));
    let file = silk_core::pictures::file_of(&LedgerKind::Transcript.path_in(project.path()), &picture);
    assert!(std::fs::read(&file).expect("the picture's file") == bytes, "the bytes as they were");
}

#[test]
fn clear_opens_a_new_conversation_and_leaves_the_old_one_in_the_file() {
    let (state, runtime) = runtime();
    let project = tempfile::tempdir().expect("a temporary project");
    let root = project.path();
    let mut sink = RecordingSink::new();
    let mut kernel = AgentKernel::new()
        .with_engine_factory(scripted([Reply::text("before the clear"), Reply::text("after the clear")]));
    let inputs = agent_inputs(Some(root));

    run_sync(&mut kernel, &runtime, &inputs, &mut sink);
    let old = kernel.ledger_conv_id().expect("a conversation").to_string();
    {
        let mut cx = SilkCx::new(&runtime, "uid-agent", &mut sink);
        kernel.clear(&mut cx);
    }
    assert_eq!(kernel.ledger_conv_id(), None, "Clear rotates the conversation with the ids");
    assert_eq!(kernel.persisted_turns(), 0);

    run_sync(&mut kernel, &runtime, &inputs, &mut sink);
    let new = kernel.ledger_conv_id().expect("the next run opens a second conversation").to_string();
    assert_ne!(new, old, "a cleared conversation is not appended to");
    // The cleared conversation is still a record: a transcript is not a window.
    assert_eq!(context(&runtime, root, &old).len(), 2, "the old conversation is intact");
    assert_eq!(context(&runtime, root, &new).len(), 2, "the new one starts empty");
    assert_eq!(roles(context(&runtime, root, &new)), ["user", "assistant"]);
    assert_eq!(context(&runtime, root, &new), without_row_ids(kernel.history()));

    let report = runtime.shutdown_blocking().expect("the teardown runs outside a runtime");
    assert!(report.unfinished().is_empty(), "{}", report.describe());
    drop(state);
}

#[test]
fn a_saved_state_resumes_the_same_conversation_without_duplicating_it() {
    let (state, runtime) = runtime();
    let project = tempfile::tempdir().expect("a temporary project");
    let root = project.path();
    let mut sink = RecordingSink::new();
    let mut kernel = AgentKernel::new()
        .with_engine_factory(scripted([Reply::text("the first answer"), Reply::text("the second answer")]));
    let inputs = agent_inputs(Some(root));
    run_sync(&mut kernel, &runtime, &inputs, &mut sink);
    let saved = kernel.get_state();
    let conv = kernel.ledger_conv_id().expect("a conversation").to_string();
    assert_eq!(saved["persisted_turns"], 2);

    // A reopened graph: the same conversation, the same offset, so the run
    // appends the two new turns and repeats none of the old ones.
    let mut reopened = AgentKernel::new().with_engine_factory(scripted([Reply::text("the second answer")]));
    reopened.set_state(&saved);
    assert_eq!(reopened.ledger_conv_id().as_deref(), Some(conv.as_str()));
    assert_eq!(reopened.persisted_turns(), 2);
    run_sync(&mut reopened, &runtime, &inputs, &mut sink);
    assert_eq!(reopened.ledger_conv_id().as_deref(), Some(conv.as_str()));
    assert_eq!(context(&runtime, root, &conv).len(), 4, "two old turns and two new ones");
    assert_eq!(context(&runtime, root, &conv), without_row_ids(reopened.history()));

    // A state that kept the conversation but lost its turns resumes from the
    // file — and still appends only what the new run produced.
    let mut memoryless = saved.clone();
    memoryless["history"] = json!([]);
    let mut resumed = AgentKernel::new().with_engine_factory(scripted([Reply::text("the second answer")]));
    resumed.set_state(&memoryless);
    assert!(resumed.history().is_empty(), "the state carries no turns");
    run_sync(&mut resumed, &runtime, &inputs, &mut sink);
    assert_eq!(
        resumed.history().len(),
        6,
        "the ledger's four turns read back, then this run's pair: {:?}",
        roles(resumed.history())
    );
    assert_eq!(context(&runtime, root, &conv).len(), 6, "read back, then appended once: no duplicates");
    assert_eq!(context(&runtime, root, &conv), without_row_ids(resumed.history()));

    let report = runtime.shutdown_blocking().expect("the teardown runs outside a runtime");
    assert!(report.unfinished().is_empty(), "{}", report.describe());
    drop(state);
}

#[test]
fn a_detached_run_persists_its_turns_and_hands_the_cursor_back() {
    let (state, runtime) = runtime();
    let project = tempfile::tempdir().expect("a temporary project");
    let root = project.path();
    let mut sink = RecordingSink::new();
    let live = RecordingDetachedLive::shared();
    let mut kernel = AgentKernel::new().with_engine_factory(scripted([Reply::text("hello there")]));

    {
        let mut cx = SilkCx::new(&runtime, "uid-agent", &mut sink).with_detached_live(live.clone());
        let outcome =
            kernel.compute_or_detach(&agent_inputs(Some(root)), &mut cx).expect("a detached run starts");
        assert!(matches!(outcome, ComputeOutcome::Detached { .. }), "{outcome:?}");
    }
    let outcome = live.wait_outcome(Duration::from_secs(60)).expect("the run finished");
    let DetachedOutcome::Complete { outputs, displays, state: saved, .. } = outcome else {
        panic!("the detached run failed: {outcome:?}");
    };
    assert_eq!(outputs.get(RESPONSE_PORT), Some(&json!("hello there")));
    let saved = saved.expect("a detached run hands its state back");
    let conv = saved["ledger_conv_id"].as_str().expect("the conversation it opened").to_string();
    let turns = saved["history"].as_array().expect("turns");
    assert_eq!(saved["persisted_turns"], json!(turns.len()), "the state says what was written");
    assert_eq!(saved["ledger_root"], json!(root.display().to_string()));
    assert_eq!(displays[0].1, json!("Done."), "a written transcript is not a note");
    assert_eq!(
        context(&runtime, root, &conv),
        without_row_ids(turns),
        "the file holds exactly the run's turns"
    );
    assert_eq!(roles(context(&runtime, root, &conv)), ["user", "assistant"]);

    // The host applies what the run handed back, and the next run appends.
    let mut reopened = AgentKernel::new().with_engine_factory(scripted([Reply::text("again")]));
    reopened.set_state(&saved);
    run_sync(&mut reopened, &runtime, &agent_inputs(Some(root)), &mut sink);
    assert_eq!(reopened.ledger_conv_id().as_deref(), Some(conv.as_str()), "the same conversation");
    assert_eq!(context(&runtime, root, &conv).len(), 4);

    let report = runtime.shutdown_blocking().expect("the teardown runs outside a runtime");
    assert!(report.unfinished().is_empty(), "{}", report.describe());
    drop(state);
}

#[test]
fn the_orchestrator_persists_through_its_agent_half_on_both_paths() {
    let (state, runtime) = runtime();
    let project = tempfile::tempdir().expect("a temporary project");
    let root = project.path();
    let mut sink = RecordingSink::new();
    let mut kernel = OrchestratorKernel::new()
        .with_engine_factory(scripted([Reply::text("delegated answer"), Reply::text("the detached one")]));

    // No roster: an orchestrator with no workers is its agent half, and the
    // toggle reaches that half through the same ports. Synchronous first.
    run_sync(&mut kernel, &runtime, &agent_inputs(Some(root)), &mut sink);
    let conv = kernel.agent().ledger_conv_id().expect("the agent half opened a conversation").to_string();
    assert_eq!(kernel.agent().persisted_turns(), kernel.agent().history().len());
    let stored = context(&runtime, root, &conv);
    assert_eq!(stored, without_row_ids(kernel.agent().history()));
    assert_eq!(roles(&stored), ["user", "assistant"]);
    assert_eq!(text_of(&stored[1]), "delegated answer");

    // And detached: the same ports, the same conversation, two more turns.
    let live = RecordingDetachedLive::shared();
    {
        let mut cx = SilkCx::new(&runtime, "uid-orchestrator", &mut sink).with_detached_live(live.clone());
        let started = kernel.compute_or_detach(&agent_inputs(Some(root)), &mut cx).expect("a detached run");
        assert!(matches!(started, ComputeOutcome::Detached { .. }), "{started:?}");
    }
    let outcome = live.wait_outcome(Duration::from_secs(60)).expect("the run finished");
    let DetachedOutcome::Complete { state: saved, .. } = outcome else {
        panic!("the detached orchestrator run failed: {outcome:?}");
    };
    let saved = saved.expect("the run's state");
    assert_eq!(saved["ledger_conv_id"], json!(conv), "one conversation across both paths");
    assert_eq!(saved["persisted_turns"], json!(4));
    assert_eq!(context(&runtime, root, &conv).len(), 4, "appended once, by the detached run");
    assert_eq!(text_of(&context(&runtime, root, &conv)[3]), "the detached one");
    // And the declaration offers the toggle, so a person can untick it.
    let declaration = OrchestratorKernel::declaration();
    let control = declaration["controls"]
        .as_array()
        .expect("controls")
        .iter()
        .find(|control| control["name"] == TRANSCRIPT_LEDGER_CONTROL)
        .expect("silk.orchestrator's transcript_ledger control");
    assert_eq!(control["role"], "INTERNAL");
    assert_eq!(control["default"], json!(true));

    let report = runtime.shutdown_blocking().expect("the teardown runs outside a runtime");
    assert!(report.unfinished().is_empty(), "{}", report.describe());
    drop(state);
}

#[test]
fn a_different_root_starts_a_new_conversation() {
    let (state, runtime) = runtime();
    let first = tempfile::tempdir().expect("a first project");
    let second = tempfile::tempdir().expect("a second project");
    let mut sink = RecordingSink::new();
    let mut kernel = AgentKernel::new()
        .with_engine_factory(scripted([Reply::text("in the first"), Reply::text("in the second")]));

    run_sync(&mut kernel, &runtime, &agent_inputs(Some(first.path())), &mut sink);
    let one = kernel.ledger_conv_id().expect("a conversation in the first root").to_string();
    run_sync(&mut kernel, &runtime, &agent_inputs(Some(second.path())), &mut sink);
    let two = kernel.ledger_conv_id().expect("a conversation in the second root").to_string();
    assert_ne!(one, two, "a conversation id belongs to one file");
    assert_eq!(context(&runtime, first.path(), &one).len(), 2, "the first root kept its two turns");
    assert_eq!(
        context(&runtime, second.path(), &two),
        without_row_ids(kernel.history()),
        "the second holds this run's"
    );
    assert_eq!(kernel.persisted_turns(), kernel.history().len());

    let report = runtime.shutdown_blocking().expect("the teardown runs outside a runtime");
    assert!(report.unfinished().is_empty(), "{}", report.describe());
    drop(state);
}

#[test]
fn a_ledger_that_cannot_be_written_costs_the_record_and_not_the_answer() {
    let (state, runtime) = runtime();
    let project = tempfile::tempdir().expect("a temporary project");
    let root = project.path();
    // A file where the folder goes: every write under it fails, which is what a
    // read-only project or a squatting file looks like from here.
    std::fs::write(state_dir(root), "not a directory").expect("a squatting file");
    let mut sink = RecordingSink::new();
    let mut kernel = AgentKernel::new().with_engine_factory(scripted([Reply::text("the answer anyway")]));

    let answer = run_sync(&mut kernel, &runtime, &agent_inputs(Some(root)), &mut sink);
    assert_eq!(answer, json!("the answer anyway"), "the run answered");
    assert_eq!(kernel.history().len(), 2, "and kept its conversation in memory");
    assert_eq!(kernel.ledger_conv_id(), None, "no conversation was opened");
    assert_eq!(kernel.persisted_turns(), 0, "nothing was written, so nothing is claimed");
    let notes = ledger_notes(&sink);
    assert_eq!(notes.len(), 1, "one note, not a silent failure: {notes:?}");
    assert!(notes[0].contains(".silk"), "the note names the folder: {}", notes[0]);
    let status = last_status(&sink);
    assert!(status.starts_with("Done."), "the outcome still leads: {status}");
    assert!(status.contains("The transcript was not saved"), "{status}");

    let report = runtime.shutdown_blocking().expect("the teardown runs outside a runtime");
    assert!(report.unfinished().is_empty(), "{}", report.describe());
    drop(state);
}

#[test]
fn conversation_edits_fork_and_rewind_the_ledger_too() {
    let (state, runtime) = runtime();
    let project = tempfile::tempdir().expect("a temporary project");
    let root = project.path();
    let mut sink = RecordingSink::new();
    let mut kernel = AgentKernel::new()
        .with_engine_factory(scripted([Reply::text("the first answer"), Reply::text("the second answer")]));
    let inputs = agent_inputs(Some(root));
    run_sync(&mut kernel, &runtime, &inputs, &mut sink);
    let old_conv = kernel.ledger_conv_id().expect("the parent ledger conversation");
    let parent = kernel.conv_id();
    let first = kernel.history()[0]["id"].as_str().expect("the first row id").to_string();

    let draft = edit(&mut kernel, &runtime, TalkEdit::Fork { entry: first });
    assert_eq!(draft.as_deref(), Some("ask something"));
    assert!(kernel.history().is_empty());
    assert_eq!(kernel.persisted_turns(), 0);
    let fork_conv = kernel.ledger_conv_id().expect("the forked ledger conversation");
    assert_ne!(fork_conv, old_conv);
    assert_eq!(context(&runtime, root, &old_conv).len(), 2, "the parent ledger is unchanged");

    run_sync(&mut kernel, &runtime, &inputs, &mut sink);
    assert_eq!(kernel.history().len(), 2);
    assert_eq!(kernel.persisted_turns(), 2);
    assert_eq!(context(&runtime, root, &fork_conv).len(), 2);
    assert_eq!(context(&runtime, root, &old_conv).len(), 2);

    let first = kernel.history()[0]["id"].as_str().expect("the fork's first row id").to_string();
    let draft = edit(&mut kernel, &runtime, TalkEdit::Rewind { entry: first });
    assert_eq!(draft.as_deref(), Some("ask something"));
    assert!(kernel.history().is_empty());
    assert_eq!(kernel.ledger_conv_id().as_deref(), Some(fork_conv.as_str()));
    assert_eq!(kernel.persisted_turns(), 0);
    assert!(context(&runtime, root, &fork_conv).is_empty(), "the ledger head moved back too");
    assert_eq!(context(&runtime, root, &old_conv).len(), 2);

    edit(&mut kernel, &runtime, TalkEdit::Switch { branch: parent });
    assert_eq!(kernel.ledger_conv_id().as_deref(), Some(old_conv.as_str()));
    assert_eq!(kernel.history().len(), 2);
    let report = runtime.shutdown_blocking().expect("the teardown runs outside a runtime");
    assert!(report.unfinished().is_empty(), "{}", report.describe());
    drop(state);
}

#[test]
fn a_released_state_reconciles_row_ids_without_repeating_its_prefix() {
    let (state, runtime) = runtime();
    let project = tempfile::tempdir().expect("a temporary project");
    let root = project.path();
    let (conv, first, second) = runtime.handle().block_on(async {
        let path = LedgerKind::Transcript.path_in(root);
        std::fs::create_dir_all(path.parent().expect("the ledger's folder")).expect("the folder");
        let ledger = TranscriptLedger::open_at(&runtime.ledgers, &path).await.expect("a ledger");
        let conv = ledger.create("Conversation", "tester").await.expect("a conversation");
        let first = ledger
            .append(
                &conv,
                json!({"role": "user", "content": "old question"}).as_object().unwrap().clone(),
                Links { run_id: None, files: &[] },
            )
            .await
            .unwrap();
        let second = ledger
            .append(
                &conv,
                json!({"role": "assistant", "content": "old answer"}).as_object().unwrap().clone(),
                Links { run_id: None, files: &[] },
            )
            .await
            .unwrap();
        (conv, first, second)
    });
    let mut kernel = AgentKernel::new().with_engine_factory(scripted([Reply::text("new answer")]));
    kernel.set_state(&json!({
        "conv_id": "old-branch",
        "session_id": "session-0",
        "history": [
            {"role": "user", "content": "old question"},
            {"role": "assistant", "content": "old answer"}
        ],
        "ledger_root": root.display().to_string(),
        "ledger_conv_id": conv.clone(),
        "persisted_turns": 2
    }));
    assert_eq!(kernel.history()[0]["id"], "h0");
    assert_eq!(kernel.history()[1]["id"], "h1");

    let mut sink = RecordingSink::new();
    run_sync(&mut kernel, &runtime, &agent_inputs(Some(root)), &mut sink);
    let history = kernel.history();
    assert_eq!(history.len(), 4, "{history:?}");
    assert_eq!(history[0]["id"].as_str(), Some(first.as_str()));
    assert_eq!(history[1]["id"].as_str(), Some(second.as_str()));
    assert_eq!(kernel.ledger_conv_id().as_deref(), Some(conv.as_str()));
    assert_eq!(kernel.persisted_turns(), 4);
    assert_eq!(kernel.get_state()["ledger_row_ids"], json!(true));
    let stored = context(&runtime, root, &conv);
    assert_eq!(stored.len(), 4, "the old prefix was not appended again: {stored:?}");
    assert_eq!(roles(stored.as_slice()), ["user", "assistant", "user", "assistant"]);
    assert_eq!(text_of(&stored[0]), "old question");
    assert_eq!(text_of(&stored[1]), "old answer");

    let draft = edit(&mut kernel, &runtime, TalkEdit::Fork { entry: second.clone() });
    assert_eq!(draft, None, "an assistant entry carries no composer draft");
    assert_eq!(kernel.history().len(), 2);
    assert_eq!(kernel.history()[0]["id"].as_str(), Some(first.as_str()));
    assert_eq!(kernel.history()[1]["id"].as_str(), Some(second.as_str()));
    let fork = kernel.ledger_conv_id().expect("the ledger fork succeeded");
    assert_ne!(fork, conv);
    assert_eq!(context(&runtime, root, &fork).len(), 2);
    assert_eq!(context(&runtime, root, &conv).len(), 4, "the parent ledger is unchanged");

    let report = runtime.shutdown_blocking().expect("the teardown runs outside a runtime");
    assert!(report.unfinished().is_empty(), "{}", report.describe());
    drop(state);
}

#[test]
fn a_ledger_that_cannot_fork_leaves_the_talk_edited_with_no_cursor() {
    let (_state, runtime) = runtime();
    let project = tempfile::tempdir().expect("a temporary project");
    let mut kernel = AgentKernel::new();
    kernel.set_state(&json!({
        "conv_id": "main",
        "session_id": "session-0",
        "history": [{"id": "not-a-row", "role": "user", "content": "hi"}],
        "ledger_root": project.path().display().to_string(),
        "ledger_conv_id": "missing",
        "persisted_turns": 1
    }));

    let draft = edit(&mut kernel, &runtime, TalkEdit::Fork { entry: "not-a-row".to_string() });
    assert_eq!(draft.as_deref(), Some("hi"));
    assert!(kernel.history().is_empty(), "the in-memory fork still happened");
    assert_eq!(kernel.ledger_conv_id(), None, "the next run starts a fresh ledger conversation");
    assert_eq!(kernel.persisted_turns(), 0);
    let talk = kernel.talk().expect("the shared talk");
    assert_eq!(talk.lock().unwrap().branches().len(), 2);
    let _ = runtime.shutdown_blocking();
}
