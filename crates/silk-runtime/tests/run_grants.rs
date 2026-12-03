// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Run-scoped grants (`AllowRun`, D35) across two runs that share an id.
//!
//! The registry keeps one entry per live id and the grant store keeps one set
//! per id, and a caller may hold a finished run's [`RunTask`] for as long as
//! it likes. Both facts are true at once when a run ends and another starts
//! under the same id: the late drop must leave the successor alone in *both*
//! places, or it withdraws authority the person gave to a run that is still
//! going (H1).

use std::sync::Arc;
use std::time::{Duration, Instant};

use silk_core::decision::Decision;
use silk_core::toolbox::{Floor, GrantStore};
use silk_core::{AgentLoop, RunControl, RunInput};
use silk_wire::RunId;
use silk_runtime::runs::{RunRegistry, RunSpec};

const PROJECT: &str = r"C:\work\garden";

/// A loop that asks the model and then waits: the run is live and hears a
/// stop, which is what "run 1 ends on its own" needs.
fn a_hanging_loop() -> AgentLoop {
    use silk_core::fake::{FakeEngine, Reply};
    AgentLoop::new(FakeEngine::new([Reply::Hang("thinking".into())]).boxed())
        .control(RunControl::new("a control of the caller's own"))
}

/// The loop is in its model request: the run is live.
async fn first_delta(events: &mut tokio::sync::mpsc::UnboundedReceiver<silk_core::RunEvent>) {
    let seen = tokio::time::timeout(Duration::from_secs(10), async {
        while let Some(event) = events.recv().await {
            if matches!(event.event, silk_wire::StreamEvent::Delta { .. }) {
                return true;
            }
        }
        false
    })
    .await
    .expect("the loop starts and asks the model");
    assert!(seen, "a delta means the request is in flight");
}

fn allow_run(store: &GrantStore, tool: &str) {
    let stored = store
        .grant_scoped(PROJECT, "run-a", tool, Floor::Mutating, &Decision::AllowRun, "tester", "")
        .expect("an in-memory grant cannot fail");
    assert!(stored.is_none(), "a run grant is not a standing grant");
}

fn covered(store: &GrantStore, tool: &str) -> bool {
    store.covers_scoped(PROJECT, "run-a", tool, Floor::Mutating)
}

#[tokio::test(flavor = "multi_thread")]
async fn a_late_drop_of_an_ended_run_keeps_its_successors_run_grants() {
    let grants = Arc::new(GrantStore::default());
    let registry = RunRegistry::with_grants(grants.clone());
    let id = RunId::new("run-a");

    // Run 1: live, granted `write_file` for the rest of the run, then ended
    // by its own stop. Its caller still holds the task.
    let first = registry.start(RunSpec::new(id.clone()).agent("silk")).expect("not closing");
    let (task, mut events) = first.spawn(a_hanging_loop(), RunInput::text("go"));
    first_delta(&mut events).await;
    allow_run(&grants, "write_file");
    assert!(covered(&grants, "write_file"));
    task.control().request_stop(true);
    let deadline = Instant::now() + Duration::from_secs(10);
    while !registry.is_empty() && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(registry.is_empty(), "the ended run left the registry");
    assert!(!covered(&grants, "write_file"), "and its own AllowRun grants went with it");

    // Run 2 under the reused id, granted `edit_file` for the rest of *its*
    // run.
    let second = registry.start(RunSpec::new(id.clone()).agent("silk")).expect("the id is free");
    allow_run(&grants, "edit_file");
    assert!(covered(&grants, "edit_file"));

    // The late drop of run 1's task: its entry is already gone (the registry
    // says so), so its grant guard must not speak for the id any more.
    drop(task);
    assert_eq!(registry.len(), 1, "the successor under the same id is still registered");
    assert!(
        covered(&grants, "edit_file"),
        "run 1's late drop wiped run 2's AllowRun grant: the id is not the run"
    );
    assert!(!covered(&grants, "write_file"), "run 1's own grant stayed dead");

    // And the successor's own drop still takes its grants with it.
    drop(second);
    assert!(registry.is_empty());
    assert!(
        !covered(&grants, "edit_file"),
        "a run's AllowRun grants die with it, however the id is spelled"
    );
    assert_eq!(grants.active_run_count(), 0);
}
