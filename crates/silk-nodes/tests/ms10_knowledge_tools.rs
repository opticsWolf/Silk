// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! M-S10 Wave 2's gate: the three knowledge-graph kinds, the persistent memory
//! and the sandboxed WASM tool loader, driven the way a canvas drives them.
//!
//! What is provable without a process is proved here: every declaration keeps
//! `weave-declaration-1`, every port a node emits is a value its own type accepts,
//! every refusal names the field to fix, and a memory written by one kernel is
//! read back by another one on the same file — that last one being the whole
//! point of a *persistent* memory.
//!
//! The live halves are covered by their units' own decisions:
//!
//! * a knowledge graph is a process (`okf serve`), and a fake owner for the ops
//!   surface does not exist: `silk-okf`'s scripted owner is `#[cfg(test)]` inside
//!   that crate, and its `fake-okf-serve` binary answers `/health` and the lease
//!   routes only. So what is gated here is the dry run (a context with no
//!   runtime) and every refusal that is decided *before* a daemon is asked, which
//!   is the set a canvas can produce;
//! * a `.wasm` component would have to be compiled for `wasm32-wasip2` in a test
//!   run, so what is gated here is the pin gauntlet Standing Rule 4 requires: a
//!   missing file, a non-component, a mismatched `expected_sha256`, an unpinned
//!   file, a pin that is not these bytes — and, once the pin does match, the
//!   loader's own refusal to compile what is not a component. A file that passes
//!   every check still never runs: nothing in this node calls anything.

use std::path::Path;
use std::sync::Arc;

use serde_json::{json, Value};
use silk_nodes::contract::violations;
use silk_nodes::kernel::{NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use silk_nodes::kinds::memory::{MemoryKernel, DEFAULT_NAMESPACE, RECALL_LIMIT, TOOLS};
use silk_nodes::kinds::okf_ingest::{
    looks_like_a_path, sources_of, split_list, title_of, OkfIngestKernel, Source, DRY_RUN, NO_GRAPH,
};
use silk_nodes::kinds::okf_query::{ask_params, context_text, dry_run_status, mode_of, MAX_CONTEXT_CHARS};
use silk_nodes::kinds::okf_tools::{
    floor_of as tools_floor, offered, raise_for_ingest, OkfToolsKernel, TOOL_INGEST, TOOL_READ, TOOL_SEARCH,
};
use silk_nodes::kinds::tool_loader::{
    floor_of as loader_floor, loaded_status, ToolLoaderKernel, EXEC, NEEDS_RUNTIME, NO_COMPONENT,
};
use silk_nodes::ports;
use silk_nodes::sinks::RecordingSink;
use silk_nodes::{catalog, kind};
use silk_runtime::{RuntimeConfig, SilkRuntime};

/// The five kinds this gate is about, in the order the registry lists them.
const KINDS: [&str; 5] =
    ["silk.okf_ingest", "silk.okf_query", "silk.okf_tools", "silk.memory", "silk.tool_loader"];

/// A Silk runtime on a temporary root: its own pin store, its own grants, no
/// `~/.weave/silk` and no network.
fn runtime() -> (tempfile::TempDir, Arc<SilkRuntime>) {
    let state = tempfile::tempdir().expect("a temporary root");
    let config = RuntimeConfig::at(state.path().join("silk")).environment_only();
    let runtime = SilkRuntime::builder().config(config).build().expect("a Silk runtime");
    (state, runtime)
}

/// One evaluation in a context with no runtime.
fn detached(kernel: &mut dyn SilkKernel, inputs: PortValues) -> (Result<Outputs, NodeError>, RecordingSink) {
    let mut sink = RecordingSink::new();
    let outcome = {
        let mut cx = SilkCx::detached("uid-ms10", &mut sink);
        kernel.compute(&inputs, &mut cx)
    };
    (outcome, sink)
}

/// One evaluation in a context with `runtime`.
fn live(
    runtime: &Arc<SilkRuntime>,
    kernel: &mut dyn SilkKernel,
    inputs: PortValues,
) -> (Result<Outputs, NodeError>, RecordingSink) {
    let mut sink = RecordingSink::new();
    let outcome = {
        let mut cx = SilkCx::new(runtime, "uid-ms10", &mut sink);
        kernel.compute(&inputs, &mut cx)
    };
    (outcome, sink)
}

/// The last line a node showed under a display control.
fn shown(sink: &RecordingSink, name: &str) -> String {
    sink.last_display(name).and_then(Value::as_str).unwrap_or_default().to_string()
}

/// A folder a test can write a note into.
fn workspace() -> tempfile::TempDir {
    tempfile::tempdir().expect("a temporary folder")
}

// ---------------------------------------------------------------------------
// The contract, for all five
// ---------------------------------------------------------------------------

#[test]
fn every_kind_this_gate_covers_keeps_the_declaration_contract() {
    for id in KINDS {
        let entry = kind(id).unwrap_or_else(|| panic!("{id} is not registered"));
        let declaration = entry.declaration();
        let problems = violations(&declaration);
        assert!(problems.is_empty(), "{id}: {problems:#?}");
        assert_eq!(declaration["kind"], id);
        assert_eq!(declaration["native_kernel"], id);
        assert_eq!(declaration["format"], "weave-declaration-1");
        assert_eq!(declaration["execution"], "native");
        assert_eq!(declaration["source"], "native");
        assert_eq!(declaration["language"], "rust");
        assert_eq!(declaration["provider"], "native");
        assert!(declaration["meta"].get("supersedes").is_none(), "{id} aliases a V6 class");
        assert!(declaration["state"]["api"].as_i64().is_some_and(|api| api >= 1), "{id}");
        assert!(!declaration["meta"]["description"].as_str().unwrap_or_default().is_empty(), "{id}");
    }
    let registered: Vec<&str> = catalog().iter().map(|entry| entry.id).collect();
    for id in KINDS {
        assert!(registered.contains(&id), "{id} is declared but not in the registry");
    }
    assert_eq!(registered.len(), 53, "§15.1's 38 kinds + M8 vram_manager + 14 M-S10 kinds");
}

#[test]
fn every_port_a_kind_declares_is_a_type_weave_can_make() {
    for id in KINDS {
        let declaration = kind(id).expect("a registered kind").declaration();
        for (direction, ports) in [("inputs", "inputs"), ("outputs", "outputs")] {
            for port in declaration[ports].as_array().into_iter().flatten() {
                let datatype = port["datatype"].as_str().unwrap_or_default();
                let known = silk_wire::PORT_TYPES.iter().any(|known| known.name == datatype)
                    || matches!(
                        datatype,
                        "any"
                            | "bool"
                            | "dict"
                            | "exec"
                            | "float"
                            | "int"
                            | "json"
                            | "list"
                            | "map"
                            | "str"
                            | "string"
                            | "table"
                            | "path"
                            | "filepath"
                            | "dirpath"
                    );
                assert!(known, "{id}: {direction}.{} is {datatype}", port["name"]);
            }
        }
    }
}

#[test]
fn every_kernels_own_declaration_is_the_one_the_registry_publishes() {
    // `SilkKernel::declaration` is an associated function, so each kind states
    // its own here: what a node reports about itself has to be the file the
    // catalogue ships, or a canvas and a saved graph disagree about the ports.
    let declared: [(&str, Value); 5] = [
        ("silk.okf_ingest", OkfIngestKernel::declaration()),
        ("silk.okf_query", silk_nodes::kinds::okf_query::OkfQueryKernel::declaration()),
        ("silk.okf_tools", OkfToolsKernel::declaration()),
        ("silk.memory", MemoryKernel::declaration()),
        ("silk.tool_loader", ToolLoaderKernel::declaration()),
    ];
    for (id, declaration) in declared {
        let entry = kind(id).expect("a registered kind");
        assert_eq!(declaration, entry.declaration(), "{id}: the kernel's declaration is not the file's");
    }
}

#[test]
fn a_node_just_dropped_on_a_canvas_answers_instead_of_failing() {
    // What a canvas gets when nothing is wired yet: every kind here answers, shows
    // one line a person can act on, and fails at nothing. A memory is the one that
    // needs a file to be a memory, so it is given one — its own refusal with no
    // path at all is `the_default_memory_lives_under_the_runtime_root_*` above.
    let folder = workspace();
    let store = folder.path().join("memory.jsonl");
    for id in KINDS {
        let entry = kind(id).expect("a registered kind");
        let mut kernel = (entry.make)();
        let mut inputs = PortValues::new();
        if id == "silk.memory" {
            inputs = inputs.with("db_path", store.to_string_lossy());
        }
        let (outcome, sink) = detached(&mut *kernel, inputs);
        let outputs = outcome.unwrap_or_else(|error| panic!("{id}: {}", error.message));
        assert!(!sink.frames().is_empty(), "{id} showed nothing at all");
        assert!(!outputs.is_empty(), "{id} produced nothing at all");
    }
}

// ---------------------------------------------------------------------------
// silk.okf_ingest
// ---------------------------------------------------------------------------

#[test]
fn an_ingest_with_no_graph_ingests_nothing_and_says_which_wire_to_make() {
    let (outcome, sink) = detached(&mut OkfIngestKernel, PortValues::new());
    let outputs = outcome.expect("a missing graph is not a failure");
    assert_eq!(outputs.get("ingested_count"), Some(&json!(0)));
    assert_eq!(outputs.get("knowledge_graph"), Some(&Value::Null));
    let report = outputs.get("job_report").expect("a report");
    assert_eq!(report["mode"], DRY_RUN);
    assert_eq!(report["sources"], json!([]));
    assert_eq!(report["note"], NO_GRAPH);
    assert_eq!(shown(&sink, "status"), NO_GRAPH);
}

#[test]
fn an_ingest_with_no_runtime_writes_nothing_and_reports_every_source() {
    let folder = workspace();
    let note = folder.path().join("note.md");
    std::fs::write(&note, "# a note\n\nsomething worth keeping\n").expect("a note");
    let inputs = PortValues::new()
        .with("knowledge_graph", json!({"db_path": "knowledge/db.db"}))
        .with(
            "sources",
            json!([note.to_string_lossy(), "C:/nowhere/gone.md", "this sentence is prose, and stays prose",]),
        )
        .with("tags", "alpha, beta");

    let (outcome, sink) = detached(&mut OkfIngestKernel, inputs);
    let outputs = outcome.expect("a dry run is not a failure");
    assert_eq!(outputs.get("ingested_count"), Some(&json!(0)), "nothing was written");
    let report = outputs.get("job_report").expect("a report");
    assert_eq!(report["mode"], DRY_RUN);
    assert_eq!(report["tags"], json!(["alpha", "beta"]));
    let rows = report["sources"].as_array().expect("rows");
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0]["kind"], "file");
    assert_eq!(rows[0]["would"], "import");
    assert_eq!(rows[1]["kind"], "missing");
    assert_eq!(rows[1]["ok"], json!(false), "a file that is not there is never remembered");
    assert_eq!(rows[2]["kind"], "text");
    assert_eq!(rows[2]["would"], "ingest");
    assert_eq!(rows[2]["title"], "this sentence is prose, and stays prose");
    let status = shown(&sink, "status");
    assert!(status.starts_with("dry run: 3 source(s) ready"), "{status}");
    // The handle passes through, so the graph can be queried downstream.
    assert_eq!(outputs.get("knowledge_graph"), Some(&json!({"db_path": "knowledge/db.db"})));
}

#[test]
fn a_batch_with_nothing_in_it_starts_nothing() {
    // A graph is a process: a node with no sources must not launch one to write
    // nothing to. It answers with an empty report and says so.
    let inputs = PortValues::new()
        .with("knowledge_graph", json!({"db_path": "knowledge/db.db"}))
        .with("sources", json!([]));
    let (outcome, sink) = detached(&mut OkfIngestKernel, inputs);
    let outputs = outcome.expect("an empty batch is not a failure");
    assert_eq!(outputs.get("ingested_count"), Some(&json!(0)));
    let report = outputs.get("job_report").expect("a report");
    assert_eq!(report["sources"], json!([]));
    assert_eq!(report["db_path"], "knowledge/db.db");
    let status = shown(&sink, "status");
    assert!(status.starts_with("dry run: 0 source(s) ready"), "{status}");
}

#[test]
fn a_wire_that_is_not_a_graph_is_refused_by_name_before_anything_is_asked() {
    // `okf_graph` needs a `db_path`: an empty one is not a graph.
    let inputs = PortValues::new().with("knowledge_graph", json!({"lane": "a"}));
    let error = detached(&mut OkfIngestKernel, inputs).0.expect_err("a refused wire");
    assert!(error.message.contains("'knowledge_graph' is not a knowledge graph"), "{}", error.message);
    assert!(error.message.contains("db_path"), "{}", error.message);
}

#[test]
fn a_source_is_read_as_a_path_only_when_it_is_spelt_like_one() {
    assert!(looks_like_a_path("notes/2026-05-01.md"));
    assert!(looks_like_a_path("C:\\work\\note.md"));
    assert!(looks_like_a_path("report.pdf"));
    assert!(!looks_like_a_path("remember this, please"));
    assert!(!looks_like_a_path("a sentence.\nand a second line, which is prose"));
    assert!(!looks_like_a_path(""));

    let folder = workspace();
    let note = folder.path().join("kept.md");
    std::fs::write(&note, "kept\n").expect("a note");
    let sources = sources_of(Some(&json!([
        note.to_string_lossy(),
        "gone.md",
        {"text": "a fact", "title": "Fact one", "tags": ["x", "y"]},
    ])))
    .expect("three sources");
    assert_eq!(sources.len(), 3);
    assert!(matches!(&sources[0], Source::File(path) if path.ends_with("kept.md")));
    assert!(matches!(&sources[1], Source::Missing { path, .. } if path == "gone.md"));
    match &sources[2] {
        Source::Text { text, title, tags } => {
            assert_eq!(text, "a fact");
            assert_eq!(title, "Fact one");
            assert_eq!(tags, &vec!["x".to_string(), "y".to_string()]);
        }
        other => panic!("{other:?}"),
    }
    // A shape nobody can ingest names the index that carried it.
    let error = sources_of(Some(&json!(["ok.md", 42]))).expect_err("a number is not a source");
    assert!(error.message.contains("sources[1]"), "{}", error.message);
}

#[test]
fn a_title_is_the_first_line_cut_to_something_a_tree_can_draw() {
    assert_eq!(title_of("# Heading\n\nbody"), "# Heading");
    assert_eq!(title_of("\n\nthe second line\n"), "the second line");
    assert_eq!(title_of("   "), "Untitled");
    assert_eq!(title_of(&"x".repeat(200)).chars().count(), 80);
    assert_eq!(split_list(" a, b ,, c "), vec!["a", "b", "c"]);
    assert!(split_list("").is_empty());
}

// ---------------------------------------------------------------------------
// silk.okf_query
// ---------------------------------------------------------------------------

#[test]
fn a_query_with_no_graph_returns_nothing_and_says_which_wire_to_make() {
    let inputs = PortValues::new().with("query", "what did we decide");
    let (outcome, sink) = detached(&mut silk_nodes::kinds::okf_query::OkfQueryKernel, inputs);
    let outputs = outcome.expect("a missing graph is not a failure");
    assert_eq!(outputs.get("results"), Some(&json!([])));
    assert_eq!(outputs.get("context_text"), Some(&json!("")));
    assert_eq!(outputs.get("count"), Some(&json!(0)));
    assert_eq!(shown(&sink, "status"), NO_GRAPH);
}

#[test]
fn a_mode_is_one_of_the_four_and_a_typo_names_itself() {
    let inputs = PortValues::new().with("mode", "vector");
    assert_eq!(mode_of(&inputs).unwrap(), "vector");
    assert_eq!(mode_of(&PortValues::new()).unwrap(), "hybrid");
    let error = mode_of(&PortValues::new().with("mode", "semantic")).expect_err("a typo");
    assert!(error.message.contains("hybrid, vector, keyword, graph"), "{}", error.message);
}

#[test]
fn each_mode_asks_a_different_question() {
    // Hybrid overrides nothing: the graph's own fused answer is the default.
    let hybrid = ask_params("why", "hybrid", 8);
    assert_eq!(hybrid.get("query"), Some(&json!("why")));
    assert_eq!(hybrid.get("limit"), Some(&json!(8)));
    assert!(hybrid.get("target").is_none(), "hybrid names no arm, so the graph decides");
    assert!(hybrid.get("rank").is_none());

    let vector = ask_params("why", "vector", 3);
    assert_eq!(vector.get("target"), Some(&json!("chunks")));
    assert_eq!(vector.get("rank"), Some(&json!("none")));

    let keyword = ask_params("why", "keyword", 3);
    assert_eq!(keyword.get("target"), Some(&json!("concepts")));
    assert_eq!(keyword.get("rank"), Some(&json!("none")));

    let graph = ask_params("why", "graph", 3);
    assert_eq!(graph.get("target"), Some(&json!("chunks")));
    assert!(graph.get("rank").is_none(), "a walk still wants the graph's own order");
}

#[test]
fn a_context_block_is_prose_without_scores_and_stops_at_its_bound() {
    let results = vec![
        json!({"title": "Alpha", "chunk_text": "one", "relevance_score": 0.9}),
        json!({"title": "Alpha", "chunk_text": "one"}),
        json!({"title": "Beta", "description": "two"}),
        json!({"concept_id": "concept:gamma"}),
    ];
    let text = context_text(&results);
    assert_eq!(text, "- Alpha: one\n- Beta: two\n- concept:gamma");
    assert!(!text.contains("0.9"), "a score in the context is a number a model reasons about");

    // A long tail is dropped on a line boundary rather than cut mid-word.
    let long: Vec<Value> =
        (0..200).map(|n| json!({"title": format!("hit {n}"), "chunk_text": "x".repeat(50)})).collect();
    let bounded = context_text(&long);
    assert!(bounded.len() <= MAX_CONTEXT_CHARS + 64, "{}", bounded.len());
    assert!(!bounded.ends_with('x') || bounded.ends_with(&"x".repeat(50)), "cut mid-line");
    assert!(bounded.starts_with("- hit 0: "), "{bounded}");
}

#[test]
fn a_dry_run_says_what_would_have_been_asked() {
    assert_eq!(
        dry_run_status("why", "hybrid", "knowledge/db.db"),
        "dry run: 'why' would be asked in hybrid, nothing read · knowledge/db.db"
    );
    assert_eq!(
        dry_run_status("", "graph", "db"),
        "dry run: '(newest)' would be asked in graph, nothing read · db"
    );
}

#[test]
fn a_query_with_a_graph_but_no_runtime_still_answers_nothing() {
    let inputs =
        PortValues::new().with("knowledge_graph", json!({"db_path": "knowledge/db.db"})).with("query", "why");
    let (outcome, sink) = detached(&mut silk_nodes::kinds::okf_query::OkfQueryKernel, inputs);
    let outputs = outcome.expect("a dry run is not a failure");
    assert_eq!(outputs.get("count"), Some(&json!(0)));
    let status = shown(&sink, "status");
    assert!(status.starts_with("dry run: 'why' would be asked in hybrid"), "{status}");
}

// ---------------------------------------------------------------------------
// silk.okf_tools
// ---------------------------------------------------------------------------

#[test]
fn a_toolset_offers_only_what_a_person_turned_on() {
    assert_eq!(offered(true, true, false), vec![TOOL_SEARCH, TOOL_READ]);
    assert_eq!(offered(false, false, true), vec![TOOL_INGEST]);
    assert!(offered(false, false, false).is_empty());
    // The default: search and read, never ingest.
    let (outcome, _sink) = detached(
        &mut OkfToolsKernel,
        PortValues::new().with("knowledge_graph", json!({"db_path": "knowledge/db.db"})),
    );
    let outputs = outcome.expect("a toolset");
    assert_eq!(outputs.get("tools"), Some(&json!([TOOL_SEARCH, TOOL_READ])));
    let descriptor = outputs.get("toolset").expect("a descriptor").clone();
    ports::validate("silk_toolset", &descriptor).expect("a toolset a toolbox accepts");
    assert_eq!(descriptor["approval_floor"], "read");
    assert_eq!(descriptor["recipe"][0]["source"], "knowledge");
    assert_eq!(descriptor["recipe"][0]["db_path"], "knowledge/db.db");
}

#[test]
fn offering_ingest_raises_the_floor_rather_than_letting_a_write_through_at_read() {
    assert_eq!(raise_for_ingest("read", true), ("write", true));
    assert_eq!(raise_for_ingest("read", false), ("read", false));
    assert_eq!(raise_for_ingest("write", true), ("write", false));
    assert_eq!(tools_floor("READ").unwrap(), "read");
    assert_eq!(tools_floor("").unwrap(), "read");
    assert!(tools_floor("exec").is_err(), "a knowledge tool is never a run");

    let inputs = PortValues::new()
        .with("knowledge_graph", json!({"db_path": "knowledge/db.db"}))
        .with("allow_ingest", true);
    let (outcome, sink) = detached(&mut OkfToolsKernel, inputs);
    let outputs = outcome.expect("a toolset");
    assert_eq!(outputs.get("tools"), Some(&json!([TOOL_SEARCH, TOOL_READ, TOOL_INGEST])));
    let descriptor = outputs.get("toolset").expect("a descriptor").clone();
    assert_eq!(descriptor["approval_floor"], "write", "Ingest writes: the floor says so");
    ports::validate("silk_toolset", &descriptor).expect("a toolset a toolbox accepts");
    let status = shown(&sink, "status");
    assert!(status.contains("floor raised to write for ingest"), "{status}");
}

#[test]
fn a_toolset_with_no_graph_is_no_toolset() {
    let (outcome, sink) = detached(&mut OkfToolsKernel, PortValues::new());
    let outputs = outcome.expect("a missing graph is not a failure");
    assert_eq!(outputs.get("toolset"), Some(&Value::Null));
    assert_eq!(outputs.get("tools"), Some(&json!([])));
    assert_eq!(shown(&sink, "status"), NO_GRAPH);
}

// ---------------------------------------------------------------------------
// silk.memory
// ---------------------------------------------------------------------------

#[test]
fn what_one_kernel_remembers_another_kernel_reads_back_from_the_same_file() {
    let folder = workspace();
    let store = folder.path().join("memories.jsonl");

    // The first run learns two things.
    let inputs = PortValues::new()
        .with("db_path", store.to_string_lossy())
        .with("namespace", "team")
        .with("write_entries", json!([{"key": "standup", "text": "standup moved to 9:30"}]));
    let (outcome, sink) = detached(&mut MemoryKernel, inputs);
    let written = outcome.expect("a write");
    assert_eq!(written.get("memories").and_then(Value::as_array).map(Vec::len), Some(1));
    let status = shown(&sink, "status");
    assert!(status.starts_with("1 written"), "{status}");

    // A *second* kernel, over the same path: this is what "persistent" means.
    let inputs = PortValues::new().with("db_path", store.to_string_lossy()).with("query", "standup");
    let (outcome, _sink) = detached(&mut MemoryKernel, inputs);
    let outputs = outcome.expect("a read");
    let memories = outputs.get("memories").expect("memories").as_array().cloned().unwrap_or_default();
    assert_eq!(memories.len(), 1, "{memories:?}");
    assert_eq!(memories[0]["key"], "standup");
    assert_eq!(memories[0]["text"], "standup moved to 9:30");
    assert!(memories[0]["at"].as_str().is_some_and(|at| !at.is_empty()), "a memory says when");
    assert_eq!(outputs.get("context_text"), Some(&json!("- standup moved to 9:30")));

    // And it is a file a person can read.
    let text = std::fs::read_to_string(&store).expect("the file is there");
    assert_eq!(text.lines().count(), 1);
    let line: Value = serde_json::from_str(text.lines().next().unwrap()).expect("one JSON line");
    assert_eq!(line["key"], "standup");
}

#[test]
fn remembering_the_same_thing_twice_is_one_memory_and_the_last_write_wins() {
    let folder = workspace();
    let store = folder.path().join("memory.jsonl");
    let first = PortValues::new()
        .with("db_path", store.to_string_lossy())
        .with("write_entries", json!([{"key": "port", "text": "the port is 8080"}]));
    detached(&mut MemoryKernel, first).0.expect("a write");
    let second = PortValues::new()
        .with("db_path", store.to_string_lossy())
        .with("write_entries", json!([{"key": "port", "text": "the port is 9090"}]));
    detached(&mut MemoryKernel, second).0.expect("a correction");

    let read = PortValues::new().with("db_path", store.to_string_lossy()).with("query", "port");
    let (outcome, _sink) = detached(&mut MemoryKernel, read);
    let outputs = outcome.expect("a read");
    let memories = outputs.get("memories").and_then(Value::as_array).cloned().unwrap_or_default();
    assert_eq!(memories.len(), 1, "one key is one memory: {memories:?}");
    assert_eq!(memories[0]["text"], "the port is 9090");
}

#[test]
fn a_memory_with_no_key_is_keyed_by_what_it_says() {
    let folder = workspace();
    let store = folder.path().join("memory.jsonl");
    let inputs = PortValues::new()
        .with("db_path", store.to_string_lossy())
        .with("write_entries", json!(["The build needs Node 22", "The build needs Node 22"]));
    let (outcome, sink) = detached(&mut MemoryKernel, inputs);
    outcome.expect("a write");
    assert!(shown(&sink, "status").starts_with("2 written"), "{}", shown(&sink, "status"));

    let read = PortValues::new().with("db_path", store.to_string_lossy());
    let (outcome, _sink) = detached(&mut MemoryKernel, read);
    let outputs = outcome.expect("a read");
    let memories = outputs.get("memories").and_then(Value::as_array).cloned().unwrap_or_default();
    assert_eq!(memories.len(), 1, "the same sentence twice is one memory: {memories:?}");
    assert_eq!(memories[0]["key"], "the-build-needs-node-22");
}

#[test]
fn the_ceiling_is_on_the_folded_memory_not_on_the_file() {
    let folder = workspace();
    let store = folder.path().join("memory.jsonl");
    let written = PortValues::new().with("db_path", store.to_string_lossy()).with("max_entries", 3).with(
        "write_entries",
        json!([
            {"key": "one", "text": "first"},
            {"key": "two", "text": "second"},
            {"key": "three", "text": "third"},
            {"key": "four", "text": "fourth"},
        ]),
    );
    detached(&mut MemoryKernel, written).0.expect("a write past the ceiling");
    let text = std::fs::read_to_string(&store).expect("the file is there");
    assert_eq!(text.lines().count(), 3, "the oldest key went: {text}");
    assert!(!text.contains("\"one\""), "{text}");

    let read = PortValues::new().with("db_path", store.to_string_lossy()).with("query", "third");
    let (outcome, _sink) = detached(&mut MemoryKernel, read);
    let outputs = outcome.expect("a read");
    assert_eq!(outputs.get("count"), None);
    let memories = outputs.get("memories").and_then(Value::as_array).cloned().unwrap_or_default();
    assert_eq!(memories.len(), 1);
}

#[test]
fn an_empty_query_recalls_the_newest_and_a_query_matches_every_term() {
    let folder = workspace();
    let store = folder.path().join("memory.jsonl");
    let written = PortValues::new().with("db_path", store.to_string_lossy()).with(
        "write_entries",
        json!([
            {"key": "a", "text": "the deploy needs a token", "tags": ["deploy"]},
            {"key": "b", "text": "the port is 8080", "tags": ["net"]},
            {"key": "c", "text": "a token expires", "tags": []},
        ]),
    );
    detached(&mut MemoryKernel, written).0.expect("a write");

    let newest = PortValues::new().with("db_path", store.to_string_lossy());
    let (outcome, _sink) = detached(&mut MemoryKernel, newest);
    let outputs = outcome.expect("a read");
    let memories = outputs.get("memories").and_then(Value::as_array).cloned().unwrap_or_default();
    assert_eq!(memories.len(), 3);
    assert_eq!(memories[0]["key"], "c", "newest first");

    // Every term has to appear: `token` alone matches two, `token deploy` one.
    let both = PortValues::new().with("db_path", store.to_string_lossy()).with("query", "token deploy");
    let (outcome, _sink) = detached(&mut MemoryKernel, both);
    let outputs = outcome.expect("a read");
    let memories = outputs.get("memories").and_then(Value::as_array).cloned().unwrap_or_default();
    assert_eq!(memories.len(), 1, "{memories:?}");
    assert_eq!(memories[0]["key"], "a");

    // A tag is part of what a memory says.
    let by_tag = PortValues::new().with("db_path", store.to_string_lossy()).with("query", "net");
    let (outcome, _sink) = detached(&mut MemoryKernel, by_tag);
    let outputs = outcome.expect("a read");
    assert_eq!(outputs.get("memories").and_then(Value::as_array).map(Vec::len), Some(1));

    // And the recall is bounded.
    assert_eq!(RECALL_LIMIT, 8);
}

#[test]
fn a_memory_emits_the_three_tools_a_toolbox_narrows() {
    let folder = workspace();
    let store = folder.path().join("memory.jsonl");
    let inputs = PortValues::new().with("db_path", store.to_string_lossy()).with("namespace", "work");
    let (outcome, _sink) = detached(&mut MemoryKernel, inputs);
    let outputs = outcome.expect("a read");
    let descriptor = outputs.get("toolset").expect("a descriptor").clone();
    ports::validate("silk_toolset", &descriptor).expect("a toolset a toolbox accepts");
    assert_eq!(descriptor["tools"], json!(TOOLS));
    assert_eq!(descriptor["namespace"], "work");
    assert_eq!(descriptor["recipe"][0]["source"], "memory");
    assert_eq!(descriptor["path"], json!(store.to_string_lossy()));
}

#[test]
fn the_default_memory_lives_under_the_runtime_root_and_needs_one_to_find_it() {
    // No path and no runtime: there is no root to default to, so it says so.
    let error = detached(&mut MemoryKernel, PortValues::new()).0.expect_err("no root");
    assert!(error.message.contains("needs a db_path"), "{}", error.message);

    // With a runtime, the default is `<root>/memory/<namespace>.jsonl`.
    let (state, runtime) = runtime();
    let inputs = PortValues::new().with("namespace", "default-ns").with("write_entries", json!(["kept"]));
    let (outcome, _sink) = live(&runtime, &mut MemoryKernel, inputs);
    outcome.expect("a write");
    let expected = state.path().join("silk").join("memory").join("default-ns.jsonl");
    assert!(expected.is_file(), "{}", expected.display());
    assert!(std::fs::read_to_string(&expected).unwrap_or_default().contains("kept"));
    // The declared default namespace is the one a graph that never set one uses.
    assert_eq!(DEFAULT_NAMESPACE, "default");
}

#[test]
fn an_entry_with_nothing_to_remember_names_the_index_that_carried_it() {
    let folder = workspace();
    let store = folder.path().join("memory.jsonl");
    let inputs = PortValues::new()
        .with("db_path", store.to_string_lossy())
        .with("write_entries", json!([{"key": "only-a-key"}]));
    let error = detached(&mut MemoryKernel, inputs).0.expect_err("nothing to remember");
    assert!(error.message.contains("write_entries[0]"), "{}", error.message);
    assert!(error.message.contains("text"), "{}", error.message);
}

#[test]
fn a_line_a_person_broke_costs_one_entry_and_not_the_file() {
    let folder = workspace();
    let store = folder.path().join("memory.jsonl");
    std::fs::write(
        &store,
        "{\"key\":\"kept\",\"text\":\"a real entry\",\"tags\":[],\"at\":\"2026-01-01T00:00:00Z\"}\n\
         not json at all\n\
         {\"key\":\"empty\"}\n",
    )
    .expect("a hand-edited memory");
    let inputs = PortValues::new().with("db_path", store.to_string_lossy());
    let (outcome, _sink) = detached(&mut MemoryKernel, inputs);
    let outputs = outcome.expect("a broken line is not a failure");
    let memories = outputs.get("memories").and_then(Value::as_array).cloned().unwrap_or_default();
    assert_eq!(memories.len(), 1, "{memories:?}");
    assert_eq!(memories[0]["key"], "kept");
}

#[test]
fn a_memory_path_that_names_a_folder_gets_the_namespace_file_inside_it() {
    let folder = workspace();
    let inputs = PortValues::new()
        .with("db_path", folder.path().to_string_lossy())
        .with("namespace", "Team Notes")
        .with("write_entries", json!(["kept"]));
    let (outcome, _sink) = detached(&mut MemoryKernel, inputs);
    outcome.expect("a write");
    let expected = folder.path().join("team-notes.jsonl");
    assert!(expected.is_file(), "{}", expected.display());
}

// ---------------------------------------------------------------------------
// silk.tool_loader
// ---------------------------------------------------------------------------

#[test]
fn a_loader_with_no_component_loads_nothing_and_says_so() {
    let (outcome, sink) = detached(&mut ToolLoaderKernel, PortValues::new());
    let outputs = outcome.expect("no component is not a failure");
    assert_eq!(outputs.get("toolset"), Some(&Value::Null));
    assert_eq!(outputs.get("tools"), Some(&json!([])));
    assert_eq!(outputs.get("status"), Some(&json!(NO_COMPONENT)));
    assert_eq!(shown(&sink, "display_status"), NO_COMPONENT);
}

#[test]
fn a_missing_or_foreign_file_is_refused_before_any_runtime_is_asked() {
    let folder = workspace();
    let missing = PortValues::new().with("component_path", "C:/nowhere/tool.wasm");
    let (outcome, _sink) = detached(&mut ToolLoaderKernel, missing);
    let outputs = outcome.expect("a refusal is not a failure");
    assert!(outputs.get("toolset") == Some(&Value::Null));
    let status = outputs.get("status").and_then(Value::as_str).unwrap_or_default().to_string();
    assert!(status.ends_with("is not a file; nothing was loaded."), "{status}");

    // A file that is there but is not a component: refused on its suffix, so a
    // `.txt` nobody can bind is never handed to a compiler.
    let text = folder.path().join("tool.txt");
    std::fs::write(&text, "not a component").expect("a file");
    let inputs = PortValues::new().with("component_path", text.to_string_lossy());
    let (outcome, _sink) = detached(&mut ToolLoaderKernel, inputs);
    let outputs = outcome.expect("a refusal is not a failure");
    let status = outputs.get("status").and_then(Value::as_str).unwrap_or_default().to_string();
    assert!(status.ends_with("is not a .wasm component; nothing was loaded."), "{status}");
}

#[test]
fn a_digest_a_person_wrote_down_has_to_match_the_bytes() {
    let folder = workspace();
    let wasm = folder.path().join("tool.wasm");
    std::fs::write(&wasm, b"\0asm-not-really").expect("a file");
    let inputs = PortValues::new()
        .with("component_path", wasm.to_string_lossy())
        .with("expected_sha256", "0".repeat(64));
    let (outcome, _sink) = detached(&mut ToolLoaderKernel, inputs);
    let outputs = outcome.expect("a refusal is not a failure");
    let status = outputs.get("status").and_then(Value::as_str).unwrap_or_default().to_string();
    assert!(status.contains("'tool' changed: expected sha256"), "{status}");
    assert!(status.contains("A person has to approve these bytes"), "{status}");
}

#[test]
fn a_loader_without_a_runtime_loads_nothing_because_no_pin_can_be_checked() {
    let folder = workspace();
    let wasm = folder.path().join("tool.wasm");
    std::fs::write(&wasm, b"\0asm-not-really").expect("a file");
    let inputs = PortValues::new().with("component_path", wasm.to_string_lossy());
    let (outcome, _sink) = detached(&mut ToolLoaderKernel, inputs);
    let outputs = outcome.expect("a refusal is not a failure");
    assert_eq!(outputs.get("status"), Some(&json!(NEEDS_RUNTIME)));
}

#[test]
fn an_unpinned_component_never_loads_and_says_a_person_has_to_pin_it() {
    let (_state, runtime) = runtime();
    let folder = workspace();
    let wasm = folder.path().join("tool.wasm");
    std::fs::write(&wasm, b"\0asm-not-really").expect("a file");
    let inputs = PortValues::new().with("component_path", wasm.to_string_lossy());
    let (outcome, sink) = live(&runtime, &mut ToolLoaderKernel, inputs);
    let outputs = outcome.expect("a refusal is not a failure");
    assert_eq!(outputs.get("toolset"), Some(&Value::Null), "an unpinned component offers no tools");
    let status = outputs.get("status").and_then(Value::as_str).unwrap_or_default().to_string();
    assert!(status.contains("'tool' is not approved"), "{status}");
    assert!(status.contains("a person has to pin it"), "{status}");
    assert_eq!(shown(&sink, "display_status"), status);
}

#[test]
fn a_pinned_component_that_is_not_one_is_refused_by_the_loader_itself() {
    let (_state, runtime) = runtime();
    let folder = workspace();
    let wasm = folder.path().join("tool.wasm");
    std::fs::write(&wasm, b"\0asm-not-really").expect("a file");
    // A person approves exactly these bytes: every check this node makes now
    // passes, so what refuses the load is the loader's own compile.
    let pinned = runtime.pins().pin("tool", &wasm, "test", "approved by the gate");
    assert!(pinned.expect("a pin").is_some(), "the pin store could not digest the file");
    let inputs = PortValues::new().with("component_path", wasm.to_string_lossy());
    let (outcome, _sink) = live(&runtime, &mut ToolLoaderKernel, inputs);
    let outputs = outcome.expect("a refusal is not a failure");
    assert_eq!(outputs.get("toolset"), Some(&Value::Null));
    let status = outputs.get("status").and_then(Value::as_str).unwrap_or_default().to_string();
    assert!(status.contains("'tool' was refused"), "{status}");
}

#[test]
fn a_pin_that_is_not_these_bytes_is_refused_with_the_digest_it_found() {
    let (_state, runtime) = runtime();
    let folder = workspace();
    let wasm = folder.path().join("tool.wasm");
    std::fs::write(&wasm, b"\0asm-not-really").expect("a file");
    runtime.pins().pin("tool", &wasm, "test", "the first bytes").expect("a pin");
    // The file changes under the pin.
    std::fs::write(&wasm, b"\0asm-something-else").expect("new bytes");
    let inputs = PortValues::new().with("component_path", wasm.to_string_lossy());
    let (outcome, _sink) = live(&runtime, &mut ToolLoaderKernel, inputs);
    let outputs = outcome.expect("a refusal is not a failure");
    let status = outputs.get("status").and_then(Value::as_str).unwrap_or_default().to_string();
    assert!(status.contains("is pinned, but not to these bytes"), "{status}");
}

#[test]
fn the_floor_is_read_write_or_exec_and_starts_at_exec() {
    assert_eq!(loader_floor("").unwrap(), EXEC);
    assert_eq!(loader_floor("read").unwrap(), "read");
    assert_eq!(loader_floor("WRITE").unwrap(), "write");
    assert_eq!(loader_floor("exec").unwrap(), "exec");
    let error = loader_floor("sudo").expect_err("not a floor");
    assert!(error.message.contains("read, write, exec"), "{}", error.message);
    // A component is code: the line says which floor it was bound to.
    let line = loaded_status("tool", "0123456789abcdef", 2, "exec", true);
    assert_eq!(line, "tool@01234567 loaded · 2 function(s) · exec floor · pinned");
    assert_eq!(
        loaded_status("tool", "0123456789abcdef", 0, "read", false),
        "tool@01234567 loaded · 0 function(s) · read floor · not pinned"
    );
}

#[test]
fn a_grant_that_is_not_one_is_refused_rather_than_silently_widening_the_sandbox() {
    let (_state, runtime) = runtime();
    let folder = workspace();
    let wasm = folder.path().join("tool.wasm");
    std::fs::write(&wasm, b"\0asm-not-really").expect("a file");
    runtime.pins().pin("tool", &wasm, "test", "approved").expect("a pin");
    let inputs = PortValues::new()
        .with("component_path", wasm.to_string_lossy())
        .with("permissions", json!({"entries": [{"mode": "read"}]}));
    let error = live(&runtime, &mut ToolLoaderKernel, inputs).0.expect_err("a refused grant");
    assert!(error.message.contains("'permissions' is not a grant"), "{}", error.message);
}

#[test]
fn a_memory_and_a_toolset_are_values_their_own_port_types_accept() {
    // The two descriptors this gate emits are `silk_toolset` values: a toolbox
    // replays them, so they are checked as that type and not as JSON.
    let folder = workspace();
    let store = folder.path().join("memory.jsonl");
    let (outcome, _sink) =
        detached(&mut MemoryKernel, PortValues::new().with("db_path", store.to_string_lossy()));
    let descriptor = outcome.expect("a read").get("toolset").cloned().expect("a descriptor");
    ports::validate("silk_toolset", &descriptor).expect("a toolset a toolbox accepts");
    // A descriptor with no recipe is what the port refuses, which is why every
    // one of these kinds writes one.
    let broken = descriptor.as_object().map(|map| {
        let mut map = map.clone();
        map.remove("recipe");
        Value::Object(map)
    });
    assert!(ports::validate("silk_toolset", &broken.unwrap_or_default()).is_err());
    assert_eq!(Path::new(&descriptor["path"].as_str().unwrap_or_default()), store.as_path());
}
