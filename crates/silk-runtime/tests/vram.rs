// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! M8's gate: the VRAM telemetry on `silk.runtime.status`, the policies a
//! person sets, and the two things a budget may do (§20).
//!
//! Every test drives the public surface only — that is what `silk-nodes`'
//! `silk.vram_manager`, a dock and `silk-cli status` hold — and every one of
//! them starts from a runtime that has been told nothing, because that is the
//! state M8's first rule is about: a loader that nobody configured keeps its
//! own placement.

use std::sync::Arc;

use silk_runtime::{RuntimeConfig, SilkRuntime, VramPolicy};

/// A runtime over a fresh temporary root, on the test's own tokio runtime.
fn built(root: &std::path::Path) -> Arc<SilkRuntime> {
    let config = RuntimeConfig::at(root).environment_only();
    SilkRuntime::builder()
        .config(config)
        .handle(tokio::runtime::Handle::current())
        .build()
        .expect("the runtime builds")
}

#[tokio::test(flavor = "multi_thread")]
async fn a_runtime_that_was_told_nothing_places_nothing() {
    let tmp = tempfile::tempdir().unwrap();
    let rt = built(&tmp.path().join("silk"));

    // No policy, no report, no budget: the store is empty and says so.
    assert!(rt.vram.is_empty());
    assert!(rt.vram_policies().is_empty());
    assert_eq!(rt.vram_policy("gguf:qwen3-8b"), None);
    assert_eq!(rt.vram.policy("gguf:qwen3-8b"), VramPolicy::Default);
    assert!(rt.vram_targets().await.is_empty());

    // And the snapshot carries the summary, empty but named.
    let status = rt.status().await;
    assert_eq!(status.vram, silk_runtime::VramSummary::default());
    assert_eq!(status.vram.pools, 0);
    assert_eq!(status.vram.sidecars, 0);
    assert_eq!(status.vram.budget_mb, None);
    let text = status.describe();
    assert!(text.contains("vram: 0 MiB estimated"), "{text}");
    assert!(text.contains("0 pool(s), 0 sidecar(s)"), "{text}");

    let report = rt.shutdown().await;
    assert!(report.unfinished().is_empty(), "{}", report.describe());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_policy_is_recorded_overridden_and_cleared() {
    let tmp = tempfile::tempdir().unwrap();
    let rt = built(&tmp.path().join("silk"));

    let entry = rt.set_vram_policy("gguf:qwen3-8b", VramPolicy::PinGpu);
    assert_eq!(entry.policy, VramPolicy::PinGpu);
    assert!(entry.detail.contains("pinned"), "{}", entry.detail);
    // Setting a policy starts nothing: no pool is running, so nothing moved.
    assert_eq!(rt.status().await.models.len(), 0);
    assert_eq!(rt.status().await.vram.pinned, 1, "the decision is in the summary");
    assert_eq!(rt.vram_policy("gguf:qwen3-8b").map(|entry| entry.policy), Some(VramPolicy::PinGpu));

    // One statement per target: a second decision replaces the first.
    rt.set_vram_policy("gguf:qwen3-8b", VramPolicy::Evictable);
    assert_eq!(rt.vram_policies().len(), 1);
    let status = rt.status().await;
    assert_eq!(status.vram.pinned, 0);
    assert_eq!(status.vram.evictable, 1);

    // Back to the lack of a decision, which is what the loader's own placement
    // reads as.
    rt.set_vram_policy("gguf:qwen3-8b", VramPolicy::Default);
    let status = rt.status().await;
    assert_eq!(status.vram.pinned + status.vram.evictable + status.vram.demoted, 0);
    assert_eq!(status.vram.budget_mb, None);

    let report = rt.shutdown().await;
    assert!(report.unfinished().is_empty(), "{}", report.describe());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_loaders_own_number_is_the_only_one_a_sidecar_gets() {
    let tmp = tempfile::tempdir().unwrap();
    let rt = built(&tmp.path().join("silk"));

    // A host Silk never asked is unmeasured, not free.
    rt.note_vram_estimate("onnx:cuda", "cuda", 900, "the ONNX host loaded one model");
    let reported = rt.vram.estimate("onnx:cuda").expect("the report is kept");
    assert_eq!(reported.device, "cuda");
    assert_eq!(reported.estimated_mb, 900);
    // A policy set afterwards carries the facts it was decided against.
    let entry = rt.set_vram_policy("onnx:cuda", VramPolicy::PinGpu);
    assert_eq!(entry.device.as_deref(), Some("cuda"));
    assert_eq!(entry.estimated_vram_mb, Some(900));
    assert_eq!(entry.describe(), "onnx:cuda — pin_gpu (cuda, 900 MiB)");

    // `apply` finds no such host and says so rather than inventing one.
    let row = rt.apply_vram_policy("onnx:cuda").await.expect("a kept target is not an error");
    assert_eq!(row.action, silk_runtime::VramAction::Keep);
    assert!(row.detail.contains("nothing is running under that name"), "{}", row.detail);

    let report = rt.shutdown().await;
    assert!(report.unfinished().is_empty(), "{}", report.describe());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_budget_that_was_never_set_enforces_nothing() {
    let tmp = tempfile::tempdir().unwrap();
    let rt = built(&tmp.path().join("silk"));

    let report = rt.enforce_vram_budget(None).await;
    assert_eq!(report.budget_mb, None);
    assert_eq!(report.used_mb, 0);
    assert!(!report.over_budget);
    assert!(!report.changed(), "nothing may move for a ceiling nobody asked for");
    assert!(report.note.contains("no budget is set"), "{}", report.note);

    // A ceiling that is asked for is recorded, and an empty runtime is inside
    // it without anything being stopped.
    let report = rt.enforce_vram_budget(Some(8192)).await;
    assert_eq!(report.budget_mb, Some(8192));
    assert_eq!(report.used_mb, 0);
    assert!(!report.over_budget);
    assert!(report.actions.is_empty());
    assert!(report.note.contains("inside the 8192 MiB budget"), "{}", report.note);
    assert_eq!(rt.status().await.vram.budget_mb, Some(8192));

    // And clearing it is `None`, which stops enforcing.
    rt.vram.set_budget(None);
    assert_eq!(rt.status().await.vram.budget_mb, None);

    let report = rt.shutdown().await;
    assert!(report.unfinished().is_empty(), "{}", report.describe());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_pinned_target_is_never_evicted() {
    let tmp = tempfile::tempdir().unwrap();
    let rt = built(&tmp.path().join("silk"));

    rt.set_vram_policy("gguf:qwen3-8b", VramPolicy::PinGpu);
    let error = rt.evict_pool("gguf:qwen3-8b").await.unwrap_err();
    assert_eq!(
        error,
        "gguf:qwen3-8b is pinned to the GPU (pin_gpu); set it back to default before evicting it"
    );

    // With the pin gone the pool manager is asked, and a pool that is not
    // running is refused by it — not reported as stopped.
    rt.set_vram_policy("gguf:qwen3-8b", VramPolicy::Default);
    let error = rt.evict_pool("gguf:qwen3-8b").await.unwrap_err();
    assert_eq!(error, "no pool 'gguf:qwen3-8b'");

    let report = rt.shutdown().await;
    assert!(report.unfinished().is_empty(), "{}", report.describe());
}
