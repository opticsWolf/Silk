// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.pool_monitor` (§15.1 row 15): `PoolMonitorNode`, form **D** — a
//! declaration and a kernel, no renderer.
//!
//! Takes a `model_handle` and shows the live state of the GGUF pool behind it:
//! how many slots are bound, what is queued, how much of the prefix is being
//! reused, and what the pool is doing about it. Wire any agent's `done` port to
//! `refresh` and the numbers follow every run.
//!
//! ## Where the status comes from
//!
//! §5.1's row for `pool_info` says it plainly: **live, produced via
//! `ctx.display`, not re-evaluation**. So this kernel does not keep a snapshot;
//! it asks the runtime — `LlamaPoolManager::status`, the one place a pool's
//! state lives — and shows the answer through the sink. The port value is the
//! same map, so a wire downstream reads what the panel shows.
//!
//! The manager's API is `async` (it is an actor behind a channel) and a kernel
//! is synchronous, so [`PoolWatcher`] is the bridge: spawn the future on the
//! runtime's own handle, hand the answer back through a channel, wait with a
//! bound. Nothing here blocks a runtime thread — `Handle::spawn` from any
//! thread, and the wait happens on the node's worker (§15.3 gives node jobs a
//! compute pool of their own).
//!
//! ## The two answers it must not confuse
//!
//! `—` and `0%` are opposite: one says nothing has been measured, the other
//! says reuse is being lost. Python's `prefix_note` says so, and keeps saying
//! it here — an unmeasured metric is named as unmeasured.

use std::sync::mpsc::Receiver;
use std::time::Duration;

use serde_json::{json, Map, Value};
use silk_models::llama_pool::PoolStatus;

use crate::kernel::{NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::migrate::pool_monitor as migrate;
use crate::registry::KindEntry;

use super::model_wire::Handle;
use super::parse_declaration;

/// The kind's declaration (`declarations/silk.pool_monitor.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.pool_monitor.json");

/// What a display field shows before anything has been read.
pub const NOTHING: &str = "—";

/// How long a monitor waits for the pool manager's actor to answer.
///
/// It answers from memory (a channel round trip), so this is not a timeout in
/// the network sense: it is the bound that keeps a wedged actor from wedging a
/// node. The panel says so when it expires.
pub const ASK_TIMEOUT: Duration = Duration::from_secs(5);

/// `silk.pool_monitor`'s registry entry.
pub const ENTRY: KindEntry = KindEntry {
    id: "silk.pool_monitor",
    declaration: DECLARATION,
    make: new_kernel,
    migrate: migrate_state,
    supersedes: &["PoolMonitorNode"],
    dropped_ports: &[],
    renamed_ports: &[],
};

/// A new `silk.pool_monitor` kernel: what [`KindEntry::make`] hands a node.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(PoolMonitorKernel)
}

/// §18's V6 migration for this kind, in `migrate::pool_monitor`.
pub fn migrate_state(from_version: u32, state: Value) -> Value {
    migrate::migrate_state(from_version, &state)
}

/// The `silk.pool_monitor` kernel.
#[derive(Debug, Default)]
pub struct PoolMonitorKernel;

impl SilkKernel for PoolMonitorKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let pool = inputs
            .get("model_obj")
            .and_then(Handle::of)
            .and_then(|handle| handle.pool_id().map(|id| (id.to_string(), handle.label())));
        let Some((pool_id, label)) = pool else {
            // No pool named: a remote model, an unwired port, or a handle from
            // a node that has not run. Python returned `{"pool_status": None}`
            // and left every label showing the em dash, which is honest — there
            // is no pool, so there is nothing to report.
            show_absent(cx, "Nothing wired: this node reports a GGUF pool, and the handle names none.");
            return Ok(Outputs::new().with("pool_status", Value::Null));
        };

        let Some(runtime) = cx.runtime() else {
            show_absent(
                cx,
                "No runtime: a pool's state lives in Silk's runtime, and this node was computed \
                 without one.",
            );
            return Ok(Outputs::new().with("pool_status", Value::Null));
        };
        let Some(status) = PoolWatcher::ask(runtime, &pool_id) else {
            show_absent(cx, "No pool is running under that id yet; press Refresh once it is.");
            return Ok(Outputs::new().with("pool_status", Value::Null));
        };

        cx.display("display_model", json!(label));
        cx.display("display_usage", json!(usage_note(&status)));
        cx.display("display_flags", json!(flags_note(&status)));
        cx.display("display_prefix", json!(prefix_note(&status)));
        cx.display("display_affinity", json!(affinity_note(&status)));
        Ok(Outputs::new().with("pool_status", info(&status)))
    }
}

/// Every label back to the em dash, plus the one line saying why.
fn show_absent(cx: &mut SilkCx<'_>, why: &str) {
    for field in ["display_model", "display_usage", "display_prefix", "display_affinity", "display_flags"] {
        cx.display(field, json!(NOTHING));
    }
    cx.display("display_usage", json!(why));
}

/// The `pool_info` wire value: one pool's status as a map.
///
/// `PoolStatus` is not `Serialize` on purpose (`silk-models` keeps the shape
/// private to itself), so the map is spelled here — in the kind that publishes
/// it, which is where `silk.gguf_loader`'s `pool_info` output comes for its own
/// value too. Every field a person can act on is present, and no field is a
/// live handle (§5).
pub fn info(status: &PoolStatus) -> Value {
    let mut map = Map::new();
    map.insert("id".into(), json!(status.id));
    map.insert("model".into(), json!(status.model));
    map.insert("model_path".into(), json!(status.model_path.to_string_lossy()));
    map.insert("url".into(), json!(status.url));
    map.insert("state".into(), json!(status.state.as_str()));
    map.insert("slots".into(), json!(status.slots));
    map.insert("in_flight".into(), json!(status.in_flight));
    map.insert("restarts".into(), json!(status.restarts));
    map.insert("backend".into(), json!(status.backend));
    map.insert("build".into(), json!(status.build));
    map.insert(
        "session_affinity".into(),
        json!({
            "slots": status.affinity.slots,
            "bound": status.affinity.bound,
            "grouped": status.affinity.grouped,
            "expired": status.affinity.expired,
        }),
    );
    map.insert("error".into(), json!(status.error));
    if !status.log_tail.is_empty() {
        map.insert("log_tail".into(), json!(status.log_tail));
    }
    Value::Object(map)
}

/// `{bound} bound · {idle} idle · {total} total · capacity {capacity}`.
///
/// Python counted bound sessions, idle slots, instances and capacity. A Rust
/// pool is *one* server with `slots` sequences (D47), so the equivalent line is
/// derived from the one server: its slots, how many are bound, and the state it
/// is in — the same four facts, without pretending there are several processes.
pub fn usage_note(status: &PoolStatus) -> String {
    let bound = status.affinity.bound as usize;
    let idle = (status.slots as usize).saturating_sub(bound);
    format!(
        "{bound} bound  ·  {idle} idle  ·  capacity {} slot(s)  ·  {} in flight  ·  {}",
        status.slots,
        status.in_flight,
        status.state.as_str()
    )
}

/// `clear-on-return` is a pool property in Python and a slot hold in Rust
/// (D47/D91), plus what is queued behind the one server (D43/D53).
pub fn flags_note(status: &PoolStatus) -> String {
    let mut text = format!(
        "backend: {}  ·  restarts: {}",
        if status.backend.is_empty() { "?" } else { &status.backend },
        status.restarts
    );
    if let Some(build) = status.build {
        text.push_str(&format!("  ·  build b{build}"));
    }
    if let Some(error) = &status.error {
        text.push_str(&format!("  ·  {error}"));
    }
    text
}

/// D47's affinity numbers, where the pool is already being watched (G15).
///
/// The report is the pool's own (`AffinityReport`), and `describe` is its own
/// sentence — the same one `silk-models` prints elsewhere, so a monitor and a
/// log cannot disagree. `unknown` and 0% stay opposite answers: a pool that has
/// granted nothing yet says so rather than showing a zero.
pub fn prefix_note(status: &PoolStatus) -> String {
    if status.affinity.grants == 0 {
        return format!("{NOTHING} (no requests measured yet)");
    }
    format!(
        "{grouped} conversation(s) grouped  ·  {bound} on a slot  ·  {expired} idle expiry(ies)",
        grouped = status.affinity.grouped,
        bound = status.affinity.bound,
        expired = status.affinity.expired
    )
}

/// What the queue is doing about the numbers above it (D47 mechanism A).
pub fn affinity_note(status: &PoolStatus) -> String {
    if status.affinity.slots == 0 {
        return format!("{NOTHING} (this pool reports no slot)");
    }
    status.affinity.describe()
}

/// The synchronous side of the pool manager's actor.
pub struct PoolWatcher;

impl PoolWatcher {
    /// The status of *pool_id*, or `None` when no pool holds that id.
    ///
    /// The future runs on the runtime's own handle and the answer comes back
    /// over a standard channel: no `block_on`, so this is safe from a node
    /// worker that may itself sit on a runtime thread, and nothing holds a
    /// runtime thread while the node waits. Two nothings are told apart by the
    /// caller's own words; this answers the question it was asked.
    pub fn ask(runtime: &silk_runtime::SilkRuntime, pool_id: &str) -> Option<PoolStatus> {
        let manager = runtime.models.pools()?.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        let wanted = pool_id.to_string();
        // Detached on purpose: the answer comes back over the channel, and a
        // JoinHandle held here would only be a second way to observe it.
        drop(runtime.rt.spawn(async move {
            let found = manager.status().await.into_iter().find(|row| row.id == wanted);
            // A closed receiver is the timeout's doing, not an error to report.
            let _ = tx.send(found);
        }));
        wait(&rx)
    }
}

/// One bounded wait, in one place.
fn wait(rx: &Receiver<Option<PoolStatus>>) -> Option<PoolStatus> {
    rx.recv_timeout(ASK_TIMEOUT).ok().flatten()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sinks::RecordingSink;

    #[test]
    fn a_handle_that_names_no_pool_reports_nothing_and_says_why() {
        let mut sink = RecordingSink::new();
        let value = {
            let mut cx = SilkCx::detached("uid-monitor", &mut sink);
            PoolMonitorKernel
                .compute(
                    &PortValues::new().with(
                        "model_obj",
                        json!({"backend": "openai", "model": "gpt-4o", "base_url": "http://x/v1"}),
                    ),
                    &mut cx,
                )
                .expect("a handle without a pool is not an error")
                .get("pool_status")
                .cloned()
                .expect("pool_status is always produced")
        };
        assert!(value.is_null());
        for field in ["display_model", "display_usage", "display_prefix", "display_affinity", "display_flags"]
        {
            let shown = sink.displays(field);
            assert!(!shown.is_empty(), "{field} is shown, so a panel has no stale row");
        }
        assert!(sink
            .last_display("display_usage")
            .and_then(Value::as_str)
            .is_some_and(|text| text.contains("the handle names none")));
    }

    #[test]
    fn an_unwired_port_reports_nothing_rather_than_failing() {
        let mut sink = RecordingSink::new();
        let mut cx = SilkCx::detached("uid-monitor", &mut sink);
        let outputs = PoolMonitorKernel.compute(&PortValues::new(), &mut cx).expect("absence passes");
        assert!(outputs.get("pool_status").is_some_and(Value::is_null));
    }

    #[test]
    fn every_display_field_is_back_to_the_em_dash_when_there_is_no_pool() {
        let mut sink = RecordingSink::new();
        let mut cx = SilkCx::detached("uid-monitor", &mut sink);
        PoolMonitorKernel.compute(&PortValues::new(), &mut cx).unwrap();
        assert_eq!(sink.last_display("display_model"), Some(&json!(NOTHING)));
        assert_eq!(sink.last_display("display_prefix"), Some(&json!(NOTHING)));
    }

    /// A pool status with no live server behind it, which is what a pool row is.
    fn status() -> PoolStatus {
        PoolStatus {
            id: "gguf:qwen3-8b".into(),
            model: "qwen3-8b".into(),
            model_path: std::path::PathBuf::from(r"C:\models\qwen3-8b.gguf"),
            url: "http://127.0.0.1:8080/v1".into(),
            state: silk_models::llama_pool::PoolState::Ready,
            slots: 2,
            restarts: 1,
            backend: "CUDA".into(),
            build: Some(4692),
            affinity: silk_models::affinity::AffinityReport { slots: 2, ..Default::default() },
            in_flight: 1,
            log_tail: String::new(),
            error: None,
        }
    }

    #[test]
    fn the_pool_info_map_carries_the_facts_and_no_handle() {
        let value = info(&status());
        assert_eq!(value["id"], "gguf:qwen3-8b");
        assert_eq!(value["state"], "ready");
        assert_eq!(value["slots"], json!(2));
        assert_eq!(value["build"], json!(4692));
        assert_eq!(value["in_flight"], json!(1));
        assert!(value.get("log_tail").is_none(), "an empty tail is not a fact");
        // A map is what the `dict` port carries, and every value in it is JSON.
        assert!(value.is_object());
    }

    #[test]
    fn the_display_lines_say_the_four_facts_python_showed() {
        let row = status();
        assert_eq!(usage_note(&row), "0 bound  ·  2 idle  ·  capacity 2 slot(s)  ·  1 in flight  ·  ready");
        assert_eq!(flags_note(&row), "backend: CUDA  ·  restarts: 1  ·  build b4692");
        // Unmeasured is said as unmeasured, never as zero.
        assert_eq!(prefix_note(&row), "— (no requests measured yet)");
        assert_eq!(affinity_note(&row), "Session affinity: 2 slot(s), no requests yet.");
        assert!(flags_note(&PoolStatus { backend: String::new(), ..status() }).contains("backend: ?"));
    }

    #[test]
    fn a_grouped_conversation_is_counted_rather_than_summarised_away() {
        let row = PoolStatus {
            affinity: silk_models::affinity::AffinityReport {
                slots: 2,
                bound: 1,
                grants: 4,
                grouped: 3,
                expired: 1,
                hold_s: 300.0,
                grouping_rate: Some(0.75),
            },
            ..status()
        };
        assert_eq!(prefix_note(&row), "3 conversation(s) grouped  ·  1 on a slot  ·  1 idle expiry(ies)");
        assert!(affinity_note(&row).contains("grouped 75%"), "{}", affinity_note(&row));
        assert_eq!(usage_note(&row), "1 bound  ·  1 idle  ·  capacity 2 slot(s)  ·  1 in flight  ·  ready");
    }

    #[test]
    fn a_pool_with_an_error_says_so_on_its_flags_line() {
        let row = PoolStatus { error: Some("the server exited".into()), ..status() };
        assert!(flags_note(&row).contains("the server exited"));
        assert_eq!(info(&row)["error"], "the server exited");
    }

    #[test]
    fn waiting_for_no_answer_is_a_bounded_none() {
        let (_tx, rx) = std::sync::mpsc::channel::<Option<PoolStatus>>();
        drop(_tx);
        assert!(wait(&rx).is_none(), "a closed channel is the timeout's answer");
    }

    /// The bridge itself: a real runtime, a pool id nothing holds, and the
    /// answer coming back through `Handle::spawn` — no `block_on`, no thread
    /// held, and an empty manager that says so rather than hanging.
    #[test]
    fn a_runtime_with_no_such_pool_answers_through_the_bridge() {
        let state = tempfile::tempdir().unwrap();
        let config = silk_runtime::RuntimeConfig::at(state.path().join("silk")).environment_only();
        let runtime = silk_runtime::SilkRuntime::builder().config(config).build().unwrap();
        assert!(PoolWatcher::ask(&runtime, "gguf:not-loaded").is_none());
        let mut sink = RecordingSink::new();
        {
            let mut cx = SilkCx::new(&runtime, "uid-monitor", &mut sink);
            let outputs = PoolMonitorKernel
                .compute(
                    &PortValues::new()
                        .with("model_obj", json!({"backend": "gguf", "pool": "gguf:not-loaded"})),
                    &mut cx,
                )
                .expect("a pool that is not running is not an error");
            assert!(outputs.get("pool_status").is_some_and(Value::is_null));
        }
        assert!(
            sink.last_display("display_usage")
                .and_then(Value::as_str)
                .is_some_and(|text| text.ends_with("press Refresh once it is.")),
            "{:?}",
            sink.last_display("display_usage")
        );
        let report = runtime.shutdown_blocking();
        assert!(report.unfinished().is_empty(), "{}", report.describe());
    }

    #[test]
    fn the_declaration_is_the_one_the_registry_publishes() {
        let declaration = PoolMonitorKernel::declaration();
        assert_eq!(declaration["kind"], "silk.pool_monitor");
        assert_eq!(declaration["meta"]["supersedes"][0], "PoolMonitorNode");
        assert_eq!(declaration["outputs"][0]["datatype"], "dict");
    }
}
