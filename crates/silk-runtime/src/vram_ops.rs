// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The execution half of §20's VRAM manager: what a policy *does* to a target,
//! and what a budget *stops* to hold a ceiling.
//!
//! [`vram`](crate::vram) is the store and the vocabulary — a policy, a loader's
//! own estimate, a ceiling, and the dull rules
//! [`eviction_order`](crate::vram::eviction_order) decides by. Nothing there
//! touches a manager. This module is the other half: the functions that have to
//! reach a `llama-server` pool to restart or stop it, and the ones that read the
//! runtime's own snapshot instead of guessing what is running.
//!
//! ```text
//! set_policy   ── record a decision, with the facts it was made against
//! targets      ── the snapshot's rows, as a budget sees them
//! apply_policy ── demote / pin / keep, and say which
//! evict        ── stop one pool, unless the person pinned it
//! enforce      ── demote the marked, then evict until the estimate fits
//! ```
//!
//! Every function here takes the narrow borrows it actually needs — the
//! [`VramRegistry`], the pool manager when there is one, a
//! [`RuntimeStatus`] — and never a `SilkRuntime`. That is what keeps these rules
//! readable on their own, and what makes `SilkRuntime`'s own methods the
//! one-line delegates a caller reads.

use std::collections::BTreeSet;

use silk_models::llama_pool::LlamaPoolManager;

use crate::status::{OkfRow, OnnxRow, PoolRow, RuntimeStatus};
use crate::vram::{
    eviction_order, used_mb, VramAction, VramActionRow, VramBudgetReport, VramPolicy, VramPolicyEntry,
    VramRegistry, VramSummary, VramTarget,
};

/// The target name an `embroider` model host is filed under: `onnx:cuda`.
pub(crate) fn onnx_target(device: &str) -> String {
    format!("onnx:{device}")
}

/// The target name a plugin host is filed under: `onnx:<device>` for the
/// `embroider` model host (the historical name a wired ONNX handle asks for),
/// and `<plugin>:<device>` for the converter host so two hosts on one device
/// cannot collide.
pub(crate) fn host_target_name(plugin: &str, device: &str) -> String {
    if plugin.is_empty() || plugin == "embroider" {
        onnx_target(device)
    } else {
        format!("{plugin}:{device}")
    }
}

/// The target name a `okf serve` owner is filed under: `okf:<db>`.
pub(crate) fn okf_target(db: &str) -> String {
    format!("okf:{db}")
}

/// Record *policy* for *target*, with the facts the decision was made against.
///
/// Recording only, like [`VramRegistry::set_policy`]: what is already reported
/// is the only fact a synchronous call can stand behind.
pub(crate) fn set_policy(
    vram: &VramRegistry,
    target: impl Into<String>,
    policy: VramPolicy,
) -> VramPolicyEntry {
    let target = target.into();
    let reported = vram.estimate(&target);
    vram.set_policy(
        target,
        policy,
        reported.as_ref().map(|row| row.device.clone()),
        reported.as_ref().map(|row| row.estimated_mb),
        policy_detail(policy),
    )
}

/// The sentence recording a policy writes, and the one a status line shows.
fn policy_detail(policy: VramPolicy) -> String {
    match policy {
        VramPolicy::Default => "the loader's own placement stands".to_string(),
        VramPolicy::PinGpu => {
            "pinned: a budget may not take it, and a demote is undone when the policy is applied".to_string()
        }
        VramPolicy::DemoteCpu => {
            "asks for the CPU: applying it restarts a llama-server pool with --n-gpu-layers 0".to_string()
        }
        VramPolicy::Evictable => "may be stopped to make room, once nothing is in flight".to_string(),
    }
}

/// Everything the runtime holds room for, as an enforcement sees it: built from
/// a [`RuntimeStatus`] snapshot, so a budget and the panel beside it can never
/// disagree.
pub(crate) fn targets(status: &RuntimeStatus) -> Vec<VramTarget> {
    let mut targets = Vec::with_capacity(status.models.len() + status.onnx.len() + status.okf.len());
    targets.extend(status.models.iter().map(pool_target));
    targets.extend(status.onnx.iter().map(host_target));
    targets.extend(status.okf.iter().map(owner_target));
    targets
}

/// One pool: idle when its server is ready and no request is in flight.
fn pool_target(pool: &PoolRow) -> VramTarget {
    VramTarget {
        target: pool.id.clone(),
        kind: "pool".to_string(),
        device: pool.device.clone(),
        estimated_vram_mb: pool.estimated_vram_mb,
        idle: pool.state == "ready" && pool.in_flight == 0,
        policy: VramPolicy::parse(&pool.vram_policy).unwrap_or_default(),
    }
}

/// One plugin host: idle when no lease is out.
fn host_target(sidecar: &OnnxRow) -> VramTarget {
    VramTarget {
        target: host_target_name(&sidecar.plugin, &sidecar.device),
        kind: "onnx".to_string(),
        device: sidecar.device.clone(),
        estimated_vram_mb: sidecar.estimated_vram_mb,
        idle: sidecar.leases == 0,
        policy: VramPolicy::parse(&sidecar.vram_policy).unwrap_or_default(),
    }
}

/// One `okf serve` owner. A graph owner is a database process: it holds no GPU
/// context, and saying so is what keeps it out of a GPU total.
fn owner_target(daemon: &OkfRow) -> VramTarget {
    VramTarget {
        target: okf_target(&daemon.db),
        kind: "okf".to_string(),
        device: "cpu".to_string(),
        estimated_vram_mb: daemon.estimated_vram_mb,
        idle: daemon.leases.unwrap_or(0) == 0,
        policy: VramPolicy::parse(&daemon.vram_policy).unwrap_or_default(),
    }
}

/// Stop one `llama-server` pool, giving back the room it held (§20).
///
/// A pinned pool is refused, and so is a target on a runtime with no pool
/// manager: the pin is the person's own statement, and an answer that named a
/// stop it did not perform would be worse than the refusal.
pub(crate) async fn evict(
    vram: &VramRegistry,
    pools: Option<&LlamaPoolManager>,
    target: &str,
) -> Result<String, String> {
    if vram.policy(target).pinned() {
        return Err(format!(
            "{target} is pinned to the GPU ({}); set it back to default before evicting it",
            VramPolicy::PinGpu.as_str()
        ));
    }
    let Some(pools) = pools else {
        return Err(format!(
            "this runtime has no llama-server pool manager, so '{target}' cannot be stopped"
        ));
    };
    let cut = pools.eject(target).await?;
    Ok(match cut.is_empty() {
        true => format!("{target}: stopped"),
        false => format!("{target}: stopped ({cut})"),
    })
}

/// Carry out *target*'s recorded policy against *status*, and say what it did.
pub(crate) async fn apply_policy(
    vram: &VramRegistry,
    pools: Option<&LlamaPoolManager>,
    status: &RuntimeStatus,
    target: &str,
) -> Result<VramActionRow, String> {
    let policy = vram.policy(target);
    let row = match status.models.iter().find(|row| row.id == target) {
        Some(pool) => apply_pool_policy(pools, target, pool, policy).await?,
        None => keep_non_pool(status, target, policy),
    };
    // The store keeps the facts the decision was carried out against, so a
    // later report can say what it was pinned at.
    record_applied_policy(vram, target, policy, &row);
    Ok(row)
}

/// The pool half of [`apply_policy`]: a demote, a pin's undo, or a `Keep` with
/// the sentence saying why.
async fn apply_pool_policy(
    pools: Option<&LlamaPoolManager>,
    target: &str,
    pool: &PoolRow,
    policy: VramPolicy,
) -> Result<VramActionRow, String> {
    match policy {
        VramPolicy::DemoteCpu if pool.device != "cpu" => demote_pool(pools, target, pool).await,
        VramPolicy::PinGpu if pool.gpu_layers == Some(0) => restore_pool(pools, target, pool).await,
        _ => Ok(keep(target, &pool.device, policy, "")),
    }
}

/// Restart a pool with `--n-gpu-layers 0`: the weights move to RAM and the model
/// keeps serving, which is the difference between a demote and an evict.
async fn demote_pool(
    pools: Option<&LlamaPoolManager>,
    target: &str,
    pool: &PoolRow,
) -> Result<VramActionRow, String> {
    let pools = pools.ok_or_else(|| "this runtime has no llama-server pool manager".to_string())?;
    let detail = pools.relaunch_with_gpu_layers(target, Some(0)).await?;
    Ok(VramActionRow {
        target: target.to_string(),
        action: VramAction::DemoteCpu,
        device_before: pool.device.clone(),
        device_after: "cpu".to_string(),
        freed_mb: pool.estimated_vram_mb.unwrap_or(0),
        detail,
    })
}

/// Put a demoted pool's own offload back: `None` is llama.cpp's default, which
/// is where the server stood before the demote.
async fn restore_pool(
    pools: Option<&LlamaPoolManager>,
    target: &str,
    pool: &PoolRow,
) -> Result<VramActionRow, String> {
    let pools = pools.ok_or_else(|| "this runtime has no llama-server pool manager".to_string())?;
    let detail = pools.relaunch_with_gpu_layers(target, None).await?;
    Ok(VramActionRow {
        target: target.to_string(),
        action: VramAction::PinGpu,
        device_before: pool.device.clone(),
        device_after: "gpu".to_string(),
        freed_mb: 0,
        detail,
    })
}

/// The sidecar and unknown-name half of [`apply_policy`]: a sidecar's device
/// belongs to the process that loaded the model, and an unknown name is not a
/// pool to restart.
fn keep_non_pool(status: &RuntimeStatus, target: &str, policy: VramPolicy) -> VramActionRow {
    match sidecar_device(status, target) {
        Some(device) => keep(target, &device, policy, "its device is its own loader's to choose"),
        None => keep(
            target,
            "unknown",
            policy,
            "nothing is running under that name: the policy is recorded for when it is",
        ),
    }
}

/// Where *target*'s model is, when the snapshot lists it as a sidecar.
fn sidecar_device(status: &RuntimeStatus, target: &str) -> Option<String> {
    status
        .onnx
        .iter()
        .find(|sidecar| host_target_name(&sidecar.plugin, &sidecar.device) == target)
        .map(|sidecar| sidecar.device.clone())
        .or_else(|| {
            status.okf.iter().find(|daemon| okf_target(&daemon.db) == target).map(|_| "cpu".to_string())
        })
}

/// Keep the facts the decision was carried out against, for a target that has a
/// recorded policy: nothing is invented for a name nobody spoke about.
fn record_applied_policy(vram: &VramRegistry, target: &str, policy: VramPolicy, row: &VramActionRow) {
    if vram.entry(target).is_none() {
        return;
    }
    let reported = vram.estimate(target);
    let device =
        reported.as_ref().map(|entry| entry.device.clone()).or_else(|| Some(row.device_after.clone()));
    let estimated = reported.as_ref().map(|entry| entry.estimated_mb);
    vram.set_policy(target.to_string(), policy, device, estimated, row.detail.clone());
}

/// A [`VramActionRow`] that changed nothing, with the sentence saying why.
fn keep(target: &str, device: &str, policy: VramPolicy, why: &str) -> VramActionRow {
    let mut detail = match policy {
        VramPolicy::Default => "no policy is set, so the loader's placement stands".to_string(),
        VramPolicy::PinGpu => "pinned: nothing to move".to_string(),
        VramPolicy::DemoteCpu => "already on the CPU".to_string(),
        VramPolicy::Evictable => "marked evictable: a budget may stop it, and nothing else does".to_string(),
    };
    if !why.is_empty() {
        detail.push_str(&format!(" — {why}"));
    }
    VramActionRow {
        target: target.to_string(),
        action: VramAction::Keep,
        device_before: device.to_string(),
        device_after: device.to_string(),
        freed_mb: 0,
        detail,
    }
}

/// A `Keep` row for a target that was asked for and did not move, its device
/// unchanged on both sides.
fn keep_target(target: &VramTarget, detail: String) -> VramActionRow {
    VramActionRow {
        target: target.target.clone(),
        action: VramAction::Keep,
        device_before: target.device.clone(),
        device_after: target.device.clone(),
        freed_mb: 0,
        detail,
    }
}

/// Hold a ceiling: demote what a person marked `demote_cpu`, then stop
/// `evictable` pools until the estimate fits (§20, M8).
///
/// The rules are [`eviction_order`]'s, and they are deliberately dull: an idle
/// target goes before a busy one, the largest first, a pinned one never, an
/// unmeasured one never, and nothing at all is touched without a budget.
pub(crate) async fn enforce(
    vram: &VramRegistry,
    pools: Option<&LlamaPoolManager>,
    status: &RuntimeStatus,
    budget_mb: Option<u64>,
) -> VramBudgetReport {
    let held = targets(status);
    let used = used_mb(&held);
    let pinned = pinned_names(&held);
    let unmeasured = unmeasured_names(&held);
    let Some(budget) = budget_mb.or_else(|| vram.budget()) else {
        return no_budget_report(used, pinned, unmeasured);
    };
    let mut remaining = used;
    let mut actions = Vec::new();
    // 1. what a person explicitly asked for the CPU.
    for target in demote_candidates(&held) {
        if remaining <= budget {
            break;
        }
        let row = demote_one(vram, pools, status, target).await;
        remaining = remaining.saturating_sub(row.freed_mb);
        actions.push(row);
    }
    // 2. the pools a person marked evictable, largest idle first.
    for victim in evict_candidates(&held, budget) {
        if remaining <= budget {
            break;
        }
        let row = evict_one(vram, pools, &victim).await;
        remaining = remaining.saturating_sub(row.freed_mb);
        actions.push(row);
    }
    VramBudgetReport {
        budget_mb: Some(budget),
        used_mb: used,
        over_budget: remaining > budget,
        note: budget_note(remaining, budget, &actions),
        actions,
        pinned,
        unmeasured,
    }
}

/// The report a call with no ceiling returns: what is held, and why nothing was
/// moved. A process that has been told nothing must not relocate anything.
fn no_budget_report(used: u64, pinned: Vec<String>, unmeasured: Vec<String>) -> VramBudgetReport {
    VramBudgetReport {
        budget_mb: None,
        used_mb: used,
        over_budget: false,
        actions: Vec::new(),
        pinned,
        unmeasured,
        note: "no budget is set, so nothing was moved: a ceiling has to be asked for".to_string(),
    }
}

/// The targets a budget would have taken but the person pinned.
fn pinned_names(targets: &[VramTarget]) -> Vec<String> {
    targets
        .iter()
        .filter(|target| target.policy.pinned() && target.on_gpu())
        .map(|target| target.target.clone())
        .collect()
}

/// The targets nothing measured: neither counted as free nor evicted on a guess.
fn unmeasured_names(targets: &[VramTarget]) -> Vec<String> {
    targets
        .iter()
        .filter(|target| target.estimated_vram_mb.is_none())
        .map(|target| target.target.clone())
        .collect()
}

/// The targets step 1 may demote: a pool a person asked for the CPU, on an
/// accelerator.
fn demote_candidates(targets: &[VramTarget]) -> Vec<&VramTarget> {
    targets
        .iter()
        .filter(|target| target.policy.demotes() && target.on_gpu() && target.kind == "pool")
        .collect()
}

/// The victims step 2 may take, in the order it takes them: [`eviction_order`]
/// decides, and a sidecar is not a pool to stop from here.
fn evict_candidates(targets: &[VramTarget], budget: u64) -> Vec<VramTarget> {
    eviction_order(targets, budget).into_iter().filter(|victim| victim.kind == "pool").collect()
}

/// Demote one target, as a report row: the action when it worked, a `Keep` with
/// the reason when it did not.
async fn demote_one(
    vram: &VramRegistry,
    pools: Option<&LlamaPoolManager>,
    status: &RuntimeStatus,
    target: &VramTarget,
) -> VramActionRow {
    match apply_policy(vram, pools, status, &target.target).await {
        Ok(row) => row,
        Err(error) => keep_target(target, format!("could not be demoted: {error}")),
    }
}

/// Stop one victim, as a report row: a `Keep` carrying the refusal when the pool
/// manager would not stop it.
async fn evict_one(
    vram: &VramRegistry,
    pools: Option<&LlamaPoolManager>,
    victim: &VramTarget,
) -> VramActionRow {
    match evict(vram, pools, &victim.target).await {
        Ok(detail) => VramActionRow {
            target: victim.target.clone(),
            action: VramAction::Evict,
            device_before: victim.device.clone(),
            device_after: "stopped".to_string(),
            freed_mb: victim.estimate_mb(),
            detail,
        },
        Err(error) => keep_target(victim, error),
    }
}

/// The sentence a budget report carries: what is left, against what was asked.
fn budget_note(remaining: u64, budget: u64, actions: &[VramActionRow]) -> String {
    if remaining > budget {
        return format!(
            "still {remaining} MiB against {budget}: nothing evictable is left, and a pinned or \
             unmeasured target is not taken"
        );
    }
    match actions.is_empty() {
        true => format!("inside the {budget} MiB budget: nothing was moved"),
        false => format!("back inside the {budget} MiB budget"),
    }
}

/// The totals behind `status().vram`, from the three lists of rows.
pub(crate) fn summary(
    vram: &VramRegistry,
    models: &[PoolRow],
    onnx: &[OnnxRow],
    okf: &[OkfRow],
) -> VramSummary {
    let mut summary =
        VramSummary { pools: models.len(), sidecars: onnx.len() + okf.len(), ..Default::default() };
    let mut devices: BTreeSet<String> = BTreeSet::new();
    for row in models {
        tally(&mut summary, &mut devices, &row.device, row.estimated_vram_mb);
    }
    for row in onnx {
        tally(&mut summary, &mut devices, &row.device, row.estimated_vram_mb);
    }
    for row in okf {
        tally(&mut summary, &mut devices, "cpu", row.estimated_vram_mb);
    }
    summary.devices = devices.into_iter().collect();
    count_policies(vram, &mut summary);
    summary.budget_mb = vram.budget();
    summary.over_budget = summary.budget_mb.is_some_and(|budget| summary.estimated_mb > budget);
    summary
}

/// The pinned/evictable/demoted counts. They come from the store, not the rows:
/// a decision about a pool that is not running yet is still a decision, and a
/// row's policy is only ever the store's word restated.
fn count_policies(vram: &VramRegistry, summary: &mut VramSummary) {
    for entry in vram.policies() {
        match entry.policy {
            VramPolicy::PinGpu => summary.pinned += 1,
            VramPolicy::Evictable => summary.evictable += 1,
            VramPolicy::DemoteCpu => summary.demoted += 1,
            VramPolicy::Default => {}
        }
    }
}

/// Add one row's facts to a [`VramSummary`]: the estimate, the device it is on
/// and the policy beside it.
fn tally(
    summary: &mut VramSummary,
    devices: &mut BTreeSet<String>,
    device: &str,
    estimated_vram_mb: Option<u64>,
) {
    if !device.is_empty() && device != "unknown" {
        devices.insert(device.to_string());
    }
    match estimated_vram_mb {
        Some(mb) => {
            summary.estimated_mb += mb;
            if device == "cpu" {
                summary.cpu_mb += mb;
            } else {
                summary.gpu_mb += mb;
            }
        }
        None => summary.unmeasured += 1,
    }
}
