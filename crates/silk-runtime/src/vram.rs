// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! VRAM telemetry and the explicit VRAM manager (SILK_RUST_PLAN §20,
//! `RUST_MASTER_PLAN` Phase 6 M8).
//!
//! Silk starts sidecars that each hold a model: `llama-server` pools, the
//! plugin hosts (`embroider`, `bobine-plugin`), the `okf serve` owners. Until M8 a person could see
//! *that* they were running and not what they cost, and there was nothing
//! between "let every loader offload what it likes" and "turn the GPU off".
//! This module is the middle: one place that says what each sidecar is, where
//! its weights are, how much room it is estimated to need, and what a person
//! has decided about it.
//!
//! ```text
//! VramRegistry ─┬─ policies   target ─► VramPolicy        §20: pin / demote / evictable
//!               ├─ estimates  target ─► VramEstimateEntry a loader's own number
//!               └─ budget     Option<u64>                the ceiling to hold to
//! ```
//!
//! ## The rule this module keeps
//!
//! **Nothing moves by default.** Every loader keeps the placement it was
//! written for: a `silk.gguf_loader` still asks llama.cpp for its own offload,
//! an ONNX loader still resolves `auto` on its host, and `VramPolicy::Default`
//! — what a target nobody has spoken about has — does not pretend otherwise.
//! A placement changes only when somebody says so ([`VramPolicy::PinGpu`],
//! [`VramPolicy::DemoteCpu`]) or when a budget is set *and* enforced
//! ([`VramBudgetReport`]). That is why the store is empty at startup: a
//! process that has been told nothing must not demote anything, and "the CPU
//! fallback nobody configured" is the failure this crate is written against.
//!
//! ## Estimated, never measured
//!
//! Two kinds of number arrive here and they are kept apart:
//!
//! * a **pool's** estimate is measured by `silk-models` from the model file
//!   itself — its length for the weights, its GGUF header for the KV cache — and
//!   travels on [`PoolRow`](crate::status::PoolRow);
//! * a **sidecar's** estimate is what its own loader reported
//!   ([`SilkRuntime::note_vram_estimate`](crate::SilkRuntime::note_vram_estimate)):
//!   the ONNX host knows what it loaded and the graph owner knows what it
//!   opened, and Silk does not guess on their behalf.
//!
//! A target nothing measured has `None`, not `0`. A budget that read an
//! unmeasured sidecar as free would be wrong in the one direction that hurts
//! — it would stop something to make room that was already there.

use std::collections::BTreeMap;
use std::sync::Mutex;

use serde::{Deserialize, Serialize};

/// What a person has decided about one target's placement (§20).
///
/// A *target* is the name a manager already uses: a pool id (`gguf:<stem>` from
/// `silk-models`), `onnx:<device>` for an `embroider` host, or `okf:<db>`
/// for a `okf serve` owner. The names are the ones [`RuntimeStatus`] reports,
/// so what a person pins is what a dock lists.
///
/// [`Default`](VramPolicy::Default) is the *absence* of a decision, not a
/// placement: the loader's own choice stands, and nothing in this crate
/// restarts, demotes or evicts it.
///
/// [`RuntimeStatus`]: crate::status::RuntimeStatus
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VramPolicy {
    /// Nothing has been said: the loader's own placement stands.
    #[default]
    Default,
    /// Keep it where it is and never let a budget take it: the one target an
    /// enforcement may not stop. A pool that had been demoted is put back on
    /// the GPU's own offload when this is applied.
    PinGpu,
    /// Run it on the CPU. A llama pool is restarted with `--n-gpu-layers 0`
    /// (its weights move to RAM, the model keeps serving); a sidecar whose
    /// device its host chose is only recorded, because its loader owns that
    /// decision.
    DemoteCpu,
    /// The first thing a budget may stop, once nothing is in flight.
    Evictable,
}

impl VramPolicy {
    /// The word a status row, a wire and a display line all use.
    pub fn as_str(self) -> &'static str {
        match self {
            VramPolicy::Default => "default",
            VramPolicy::PinGpu => "pin_gpu",
            VramPolicy::DemoteCpu => "demote_cpu",
            VramPolicy::Evictable => "evictable",
        }
    }

    /// The policy *word* names, for a node's read of a control.
    pub fn parse(word: &str) -> Option<VramPolicy> {
        match word.trim().to_ascii_lowercase().as_str() {
            "default" | "" | "observe" => Some(VramPolicy::Default),
            "pin_gpu" | "pin" | "gpu" => Some(VramPolicy::PinGpu),
            "demote_cpu" | "demote" | "cpu" => Some(VramPolicy::DemoteCpu),
            "evictable" | "evict" | "evict_lru" => Some(VramPolicy::Evictable),
            _ => None,
        }
    }

    /// Whether an enforcement may not stop this target.
    pub fn pinned(self) -> bool {
        self == VramPolicy::PinGpu
    }

    /// Whether an enforcement may stop this target to make room.
    pub fn evictable(self) -> bool {
        self == VramPolicy::Evictable
    }

    /// Whether this policy asks for the CPU.
    pub fn demotes(self) -> bool {
        self == VramPolicy::DemoteCpu
    }
}

impl std::fmt::Display for VramPolicy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// What applying a policy did to one target.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum VramAction {
    /// Nothing was touched, and the detail says why.
    Keep,
    /// Protected from eviction (and put back on its loader's offload if it had
    /// been demoted).
    PinGpu,
    /// Moved to the CPU.
    DemoteCpu,
    /// Stopped, to make room.
    Evict,
}

impl VramAction {
    /// The word a report carries.
    pub fn as_str(self) -> &'static str {
        match self {
            VramAction::Keep => "keep",
            VramAction::PinGpu => "pin_gpu",
            VramAction::DemoteCpu => "demote_cpu",
            VramAction::Evict => "evict",
        }
    }
}

impl std::fmt::Display for VramAction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One policy, with the facts it was decided against.
///
/// The device and the estimate are copied at the moment the policy was set, so
/// a report can say "pinned while it was on `cuda`, at 6 GiB" even after the
/// pool has moved. Nothing here is a measurement the runtime keeps fresh: the
/// live numbers are the ones in [`RuntimeStatus`](crate::status::RuntimeStatus).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VramPolicyEntry {
    /// The pool id, `onnx:<device>` or `okf:<db>`.
    pub target: String,
    pub policy: VramPolicy,
    /// Where the target was when the policy was set (`cuda`, `cpu`, …), when
    /// anything knew.
    pub device: Option<String>,
    /// What it was estimated to need then, when anything measured it.
    pub estimated_vram_mb: Option<u64>,
    /// What setting it did, in the sentence a status line shows.
    pub detail: String,
}

impl VramPolicyEntry {
    /// One line for a display: `gguf:x — pin_gpu (cuda, 6144 MiB)`.
    pub fn describe(&self) -> String {
        let mut text = format!("{} — {}", self.target, self.policy.as_str());
        let mut facts = Vec::new();
        if let Some(device) = &self.device {
            facts.push(device.clone());
        }
        if let Some(mb) = self.estimated_vram_mb {
            facts.push(format!("{mb} MiB"));
        }
        if !facts.is_empty() {
            text.push_str(&format!(" ({})", facts.join(", ")));
        }
        text
    }
}

/// What one loader reported about a model Silk cannot measure itself.
///
/// Written by [`SilkRuntime::note_vram_estimate`](crate::SilkRuntime::note_vram_estimate)
/// and read by `status()`, so a sidecar row carries the number its own process
/// established instead of an estimate invented here.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VramEstimateEntry {
    /// `onnx:<device>`, `okf:<db>`, or the loader's own key.
    pub target: String,
    /// The device the model landed on (`cuda`, `cpu`, `dml`, …).
    pub device: String,
    pub estimated_mb: u64,
    /// Who measured it and what it is, in a sentence.
    pub note: String,
}

/// One thing the runtime holds room for, as an enforcement sees it.
///
/// Built from [`RuntimeStatus`](crate::status::RuntimeStatus) by
/// `SilkRuntime`'s own snapshot, so a budget is decided against exactly what a
/// status call reports — one source of truth, and a report that cannot disagree
/// with the panel beside it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct VramTarget {
    /// The pool id, `onnx:<device>` or `okf:<db>`.
    pub target: String,
    /// `pool`, `onnx` or `okf`.
    pub kind: String,
    /// `cuda`, `vulkan`, `metal`, `dml`, `cpu` or `unknown`.
    pub device: String,
    /// Nothing measured it: `None` is not a free model.
    pub estimated_vram_mb: Option<u64>,
    /// Whether anything is using it right now (a request in flight, a lease).
    /// An idle target is the one an eviction takes first.
    pub idle: bool,
    pub policy: VramPolicy,
}

impl VramTarget {
    /// The estimate, or `0` for the arithmetic of a budget — and *only* the
    /// arithmetic: every report names the targets it could not measure
    /// separately, so the zero never reads as a fact.
    pub fn estimate_mb(&self) -> u64 {
        self.estimated_vram_mb.unwrap_or(0)
    }

    /// Whether its weights are on an accelerator.
    pub fn on_gpu(&self) -> bool {
        !matches!(self.device.as_str(), "cpu" | "unknown" | "")
    }
}

/// What one enforcement did to one target.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct VramActionRow {
    pub target: String,
    pub action: VramAction,
    pub device_before: String,
    pub device_after: String,
    /// What the action took off the GPU, in MiB: the estimate, when the target
    /// is no longer on it.
    pub freed_mb: u64,
    pub detail: String,
}

impl VramActionRow {
    /// One line for a display.
    pub fn describe(&self) -> String {
        let mut text = format!("{}: {}", self.target, self.action.as_str());
        if self.freed_mb > 0 {
            text.push_str(&format!(" ({} MiB freed)", self.freed_mb));
        }
        if self.device_before != self.device_after {
            text.push_str(&format!(" {} -> {}", self.device_before, self.device_after));
        }
        text.push_str(&format!(" — {}", self.detail));
        text
    }
}

/// The answer to one [`SilkRuntime::enforce_vram_budget`](crate::SilkRuntime::enforce_vram_budget).
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct VramBudgetReport {
    /// The ceiling that was enforced, or `None` when none is set.
    pub budget_mb: Option<u64>,
    /// What everything Silk holds is estimated to need.
    pub used_mb: u64,
    /// Whether the used estimate is above the budget.
    pub over_budget: bool,
    /// What was done, in the order it was done.
    pub actions: Vec<VramActionRow>,
    /// Targets a budget would have taken but the person pinned.
    pub pinned: Vec<String>,
    /// Targets nothing measured: they are neither counted as free nor evicted
    /// on a guess.
    pub unmeasured: Vec<String>,
    /// One sentence for a log or a status line.
    pub note: String,
}

impl VramBudgetReport {
    /// Whether it changed anything.
    pub fn changed(&self) -> bool {
        self.actions.iter().any(|row| row.action != VramAction::Keep)
    }

    /// One line, for a display control or a log.
    pub fn describe(&self) -> String {
        let mut text = match self.budget_mb {
            Some(budget) => format!("{} of {budget} MiB estimated", self.used_mb),
            None => format!("{} MiB estimated, no budget set", self.used_mb),
        };
        if self.over_budget {
            text.push_str(" — over budget");
        }
        if !self.actions.is_empty() {
            let rows: Vec<String> = self.actions.iter().map(VramActionRow::describe).collect();
            text.push_str(&format!(": {}", rows.join("; ")));
        }
        if !self.note.is_empty() {
            text.push_str(&format!(" — {}", self.note));
        }
        text
    }
}

/// What the runtime knows about VRAM right now: `status().vram`, and the one
/// map a dock or the `silk.vram_manager` node shows at a glance.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct VramSummary {
    /// Every measured target, added up.
    pub estimated_mb: u64,
    /// The part of it not on the CPU — an accelerator, or a device nothing has
    /// named yet, which is not a claim that it is on the GPU.
    pub gpu_mb: u64,
    /// The part of it on the CPU.
    pub cpu_mb: u64,
    /// How many `llama-server` pools the estimate covers.
    pub pools: usize,
    /// How many sidecars it covers (plugin hosts plus `okf` owners).
    pub sidecars: usize,
    /// Every device in use, sorted: `cuda`, `cpu`, ….
    pub devices: Vec<String>,
    /// Targets a person pinned to the GPU.
    pub pinned: usize,
    /// Targets a person marked evictable.
    pub evictable: usize,
    /// Targets a person demoted to the CPU.
    pub demoted: usize,
    /// The ceiling a person set, if any.
    pub budget_mb: Option<u64>,
    /// Whether the estimate is above that ceiling.
    pub over_budget: bool,
    /// Targets nothing measured. Named as a count, never folded into the
    /// totals as a zero.
    pub unmeasured: usize,
}

impl VramSummary {
    /// One line for a status panel: `12480 MiB estimated (6144 on cuda, 6336 on
    /// cpu) · 2 pool(s), 1 sidecar(s) · budget 8192 MiB, over`.
    pub fn describe(&self) -> String {
        let mut text = format!("{} MiB estimated", self.estimated_mb);
        if self.estimated_mb > 0 {
            text.push_str(&format!(" ({} on a device, {} on cpu)", self.gpu_mb, self.cpu_mb));
        }
        text.push_str(&format!(" · {} pool(s), {} sidecar(s)", self.pools, self.sidecars));
        if !self.devices.is_empty() {
            text.push_str(&format!(" · {}", self.devices.join(", ")));
        }
        if self.unmeasured > 0 {
            text.push_str(&format!(" · {} unmeasured", self.unmeasured));
        }
        match self.budget_mb {
            Some(budget) if self.over_budget => text.push_str(&format!(" · budget {budget} MiB, over")),
            Some(budget) => text.push_str(&format!(" · budget {budget} MiB")),
            None => {}
        }
        text
    }
}

/// A row the registry keeps: one fact about one target, which is the key it is
/// stored under.
///
/// Both columns are keyed by the row's own target, so recording one is one
/// function for both.
trait Keyed: Clone {
    /// The target this row is about.
    fn target(&self) -> &str;
}

impl Keyed for VramPolicyEntry {
    fn target(&self) -> &str {
        &self.target
    }
}

impl Keyed for VramEstimateEntry {
    fn target(&self) -> &str {
        &self.target
    }
}

/// Record *entry* in *rows* under its own target, handing a copy back: the one
/// place a registry row is written.
///
/// The lock is held for the insert alone, and a poisoned one is used anyway — a
/// policy or an estimate is a fact about a target, so a panic elsewhere in the
/// process says nothing about it.
fn record<E: Keyed>(rows: &Mutex<BTreeMap<String, E>>, entry: E) -> E {
    rows.lock().unwrap_or_else(|e| e.into_inner()).insert(entry.target().to_string(), entry.clone());
    entry
}

/// The policy store, the loader reports, and the budget: one per process.
///
/// Every field is behind its own lock, and none is held across a call to a
/// manager: the store is a snapshot a manager reads, never a place a manager
/// waits on.
#[derive(Debug, Default)]
pub struct VramRegistry {
    policies: Mutex<BTreeMap<String, VramPolicyEntry>>,
    estimates: Mutex<BTreeMap<String, VramEstimateEntry>>,
    budget: Mutex<Option<u64>>,
}

impl VramRegistry {
    /// An empty registry: no policy, no report, no budget. What a process that
    /// has been told nothing has, and what keeps every loader's placement.
    pub fn new() -> VramRegistry {
        VramRegistry::default()
    }

    /// Record *policy* for *target*, with the facts it was decided against.
    ///
    /// Recording is all this does: nothing is restarted here, because a store
    /// that acted would make every read of a saved graph a placement decision.
    /// [`SilkRuntime::apply_vram_policy`](crate::SilkRuntime::apply_vram_policy)
    /// is what carries one out.
    pub fn set_policy(
        &self,
        target: impl Into<String>,
        policy: VramPolicy,
        device: Option<String>,
        estimated_vram_mb: Option<u64>,
        detail: impl Into<String>,
    ) -> VramPolicyEntry {
        record(
            &self.policies,
            VramPolicyEntry {
                target: target.into(),
                policy,
                device,
                estimated_vram_mb,
                detail: detail.into(),
            },
        )
    }

    /// The entry recorded for *target*, when one is.
    pub fn entry(&self, target: &str) -> Option<VramPolicyEntry> {
        self.policies.lock().unwrap_or_else(|e| e.into_inner()).get(target).cloned()
    }

    /// The policy for *target*. A target nobody spoke about is
    /// [`VramPolicy::Default`], which places nothing and evicts nothing.
    pub fn policy(&self, target: &str) -> VramPolicy {
        self.entry(target).map(|entry| entry.policy).unwrap_or_default()
    }

    /// Every recorded policy, by target.
    pub fn policies(&self) -> Vec<VramPolicyEntry> {
        self.policies.lock().unwrap_or_else(|e| e.into_inner()).values().cloned().collect()
    }

    /// Forget *target*'s policy, returning whether there was one.
    pub fn forget_policy(&self, target: &str) -> bool {
        self.policies.lock().unwrap_or_else(|e| e.into_inner()).remove(target).is_some()
    }

    /// Record what a loader measured: *estimated_mb* on *device* for *target*.
    pub fn note_estimate(
        &self,
        target: impl Into<String>,
        device: impl Into<String>,
        estimated_mb: u64,
        note: impl Into<String>,
    ) -> VramEstimateEntry {
        record(
            &self.estimates,
            VramEstimateEntry {
                target: target.into(),
                device: device.into(),
                estimated_mb,
                note: note.into(),
            },
        )
    }

    /// What was reported for *target*, when anything was.
    pub fn estimate(&self, target: &str) -> Option<VramEstimateEntry> {
        self.estimates.lock().unwrap_or_else(|e| e.into_inner()).get(target).cloned()
    }

    /// Every report, by target.
    pub fn estimates(&self) -> Vec<VramEstimateEntry> {
        self.estimates.lock().unwrap_or_else(|e| e.into_inner()).values().cloned().collect()
    }

    /// Forget *target*'s report, returning whether there was one.
    pub fn forget_estimate(&self, target: &str) -> bool {
        self.estimates.lock().unwrap_or_else(|e| e.into_inner()).remove(target).is_some()
    }

    /// The ceiling to hold to, in MiB.
    pub fn budget(&self) -> Option<u64> {
        *self.budget.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Set (or clear, with `None`) the ceiling.
    pub fn set_budget(&self, budget_mb: Option<u64>) {
        *self.budget.lock().unwrap_or_else(|e| e.into_inner()) = budget_mb;
    }

    /// Whether nothing has been recorded at all: no policy, no report, no
    /// budget. The state a fresh process is in, and the one M8's "unchanged by
    /// default" is checked against.
    pub fn is_empty(&self) -> bool {
        self.policies.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
            && self.estimates.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
            && self.budget().is_none()
    }
}

/// What *targets* are estimated to need together, in MiB.
pub fn used_mb(targets: &[VramTarget]) -> u64 {
    targets.iter().map(VramTarget::estimate_mb).sum()
}

/// The targets an over-budget enforcement stops, in the order it stops them.
///
/// The rules, in the order they decide:
///
/// 1. a target on the CPU costs no VRAM, and a target nothing measured is not
///    a candidate — evicting on a guess is how a model that fitted gets
///    stopped;
/// 2. [`VramPolicy::PinGpu`] is never a candidate: a pin is a person's word
///    against the budget's;
/// 3. only [`VramPolicy::Evictable`] targets are candidates: `Default` is the
///    loader's own placement and is left alone;
/// 4. an idle target goes before a busy one (nothing is in flight to cut), and
///    within that the largest goes first, so the fewest models are stopped.
///
/// Stops until the estimate is inside the budget, or the candidates run out —
/// which the report says, rather than pretending the budget was met.
pub fn eviction_order(targets: &[VramTarget], budget_mb: u64) -> Vec<VramTarget> {
    let mut remaining = used_mb(targets);
    let mut candidates: Vec<&VramTarget> = targets
        .iter()
        .filter(|target| {
            target.policy.evictable() && target.on_gpu() && target.estimated_vram_mb.unwrap_or(0) > 0
        })
        .collect();
    candidates.sort_by(|left, right| {
        left.idle
            .cmp(&right.idle)
            .reverse()
            .then(right.estimate_mb().cmp(&left.estimate_mb()))
            .then(left.target.cmp(&right.target))
    });
    let mut victims = Vec::new();
    for candidate in candidates {
        if remaining <= budget_mb {
            break;
        }
        remaining = remaining.saturating_sub(candidate.estimate_mb());
        victims.push(candidate.clone());
    }
    victims
}

#[cfg(test)]
mod tests {
    use super::*;

    fn target(name: &str, device: &str, mb: Option<u64>, idle: bool, policy: VramPolicy) -> VramTarget {
        VramTarget {
            target: name.to_string(),
            kind: "pool".to_string(),
            device: device.to_string(),
            estimated_vram_mb: mb,
            idle,
            policy,
        }
    }

    #[test]
    fn a_policy_is_the_word_a_report_and_a_control_use() {
        assert_eq!(VramPolicy::default(), VramPolicy::Default);
        for (policy, word) in [
            (VramPolicy::Default, "default"),
            (VramPolicy::PinGpu, "pin_gpu"),
            (VramPolicy::DemoteCpu, "demote_cpu"),
            (VramPolicy::Evictable, "evictable"),
        ] {
            assert_eq!(policy.as_str(), word);
            assert_eq!(VramPolicy::parse(word), Some(policy));
            assert_eq!(serde_json::to_value(policy).unwrap(), serde_json::json!(word));
        }
        // The node's own mode words are the same decision.
        assert_eq!(VramPolicy::parse("observe"), Some(VramPolicy::Default));
        assert_eq!(VramPolicy::parse("evict_lru"), Some(VramPolicy::Evictable));
        assert_eq!(VramPolicy::parse("nonsense"), None);
        assert!(VramPolicy::PinGpu.pinned() && !VramPolicy::PinGpu.evictable());
        assert!(VramPolicy::Evictable.evictable() && !VramPolicy::Evictable.pinned());
        assert!(VramPolicy::DemoteCpu.demotes());
    }

    #[test]
    fn a_fresh_registry_places_nothing() {
        let registry = VramRegistry::new();
        assert!(registry.is_empty());
        assert_eq!(registry.policy("gguf:qwen3-8b"), VramPolicy::Default);
        assert_eq!(registry.budget(), None);
        assert!(registry.policies().is_empty());
        assert!(registry.estimates().is_empty());
    }

    #[test]
    fn a_policy_is_kept_with_the_facts_it_was_set_against() {
        let registry = VramRegistry::new();
        let entry = registry.set_policy(
            "gguf:qwen3-8b",
            VramPolicy::PinGpu,
            Some("cuda".into()),
            Some(6144),
            "pinned by the VRAM manager",
        );
        assert_eq!(registry.policy("gguf:qwen3-8b"), VramPolicy::PinGpu);
        assert_eq!(registry.entry("gguf:qwen3-8b").as_ref(), Some(&entry));
        assert_eq!(entry.describe(), "gguf:qwen3-8b — pin_gpu (cuda, 6144 MiB)");
        // A second statement overrides the first; nothing is appended.
        registry.set_policy("gguf:qwen3-8b", VramPolicy::Evictable, None, None, "pressure");
        assert_eq!(registry.policies().len(), 1);
        assert_eq!(registry.policy("gguf:qwen3-8b"), VramPolicy::Evictable);
        assert!(registry.forget_policy("gguf:qwen3-8b"));
        assert!(!registry.forget_policy("gguf:qwen3-8b"));
        assert!(registry.is_empty(), "and the registry says so again");
    }

    #[test]
    fn a_loaders_report_is_its_own_number_and_its_own_device() {
        let registry = VramRegistry::new();
        let entry = registry.note_estimate("onnx:cuda", "cuda", 900, "the ONNX host loaded one model");
        assert_eq!(registry.estimate("onnx:cuda").as_ref(), Some(&entry));
        assert_eq!(registry.estimates().len(), 1);
        // A budget is the registry's too, and `None` clears it.
        registry.set_budget(Some(8192));
        assert_eq!(registry.budget(), Some(8192));
        assert!(!registry.is_empty(), "a budget on its own is a decision");
        registry.set_budget(None);
        assert!(registry.forget_estimate("onnx:cuda"));
        assert!(registry.is_empty());
    }

    #[test]
    fn only_an_idle_evictable_gpu_target_is_taken_and_the_biggest_goes_first() {
        let targets = vec![
            target("gguf:small", "cuda", Some(2048), true, VramPolicy::Evictable),
            target("gguf:big", "cuda", Some(8192), true, VramPolicy::Evictable),
            target("gguf:busy", "cuda", Some(4096), false, VramPolicy::Evictable),
            target("gguf:pinned", "cuda", Some(16384), true, VramPolicy::PinGpu),
            target("gguf:default", "cuda", Some(16384), true, VramPolicy::Default),
            target("gguf:cpu", "cpu", Some(16384), true, VramPolicy::Evictable),
            target("onnx:cuda", "cuda", None, true, VramPolicy::Evictable),
        ];
        assert_eq!(used_mb(&targets), 2048 + 8192 + 4096 + 16384 + 16384 + 16384);
        // Inside the budget: nothing is taken, however tempting.
        assert!(eviction_order(&targets, 100_000).is_empty());
        // Over it: the largest idle one first, then the next largest.
        let victims = eviction_order(&targets, 8192);
        let names: Vec<&str> = victims.iter().map(|victim| victim.target.as_str()).collect();
        assert_eq!(names, vec!["gguf:big", "gguf:small", "gguf:busy"]);
        // Nothing it may not take is ever in the list.
        assert!(eviction_order(&targets, 0)
            .iter()
            .all(|victim| victim.policy.evictable() && victim.on_gpu() && victim.estimate_mb() > 0));
    }

    #[test]
    fn a_target_nothing_measured_is_named_not_counted_as_free() {
        let targets = vec![
            target("gguf:measured", "cuda", Some(4096), true, VramPolicy::Evictable),
            target("onnx:cuda", "cuda", None, true, VramPolicy::Evictable),
        ];
        assert_eq!(used_mb(&targets), 4096, "an unmeasured target adds nothing");
        let victims = eviction_order(&targets, 1024);
        assert_eq!(victims.len(), 1, "the measured one is the one it can take");
    }

    #[test]
    fn a_report_says_what_it_did_and_why() {
        let row = VramActionRow {
            target: "gguf:qwen3-8b".into(),
            action: VramAction::DemoteCpu,
            device_before: "cuda".into(),
            device_after: "cpu".into(),
            freed_mb: 6144,
            detail: "restarted with --n-gpu-layers 0".into(),
        };
        assert_eq!(
            row.describe(),
            "gguf:qwen3-8b: demote_cpu (6144 MiB freed) cuda -> cpu — restarted with --n-gpu-layers 0"
        );
        let report = VramBudgetReport {
            budget_mb: Some(8192),
            used_mb: 12288,
            over_budget: true,
            actions: vec![row],
            pinned: vec!["gguf:y".into()],
            unmeasured: Vec::new(),
            note: "one target was pinned".into(),
        };
        assert!(report.changed());
        assert!(report.describe().starts_with("12288 of 8192 MiB estimated — over budget"));
        assert!(!VramBudgetReport {
            budget_mb: None,
            used_mb: 0,
            over_budget: false,
            actions: Vec::new(),
            pinned: Vec::new(),
            unmeasured: Vec::new(),
            note: String::new(),
        }
        .changed());
    }

    #[test]
    fn a_summary_names_the_devices_the_counts_and_the_budget() {
        let summary = VramSummary {
            estimated_mb: 12480,
            gpu_mb: 6144,
            cpu_mb: 6336,
            pools: 2,
            sidecars: 1,
            devices: vec!["cpu".into(), "cuda".into()],
            pinned: 1,
            evictable: 1,
            demoted: 0,
            budget_mb: Some(8192),
            over_budget: true,
            unmeasured: 1,
        };
        assert_eq!(
            summary.describe(),
            "12480 MiB estimated (6144 on a device, 6336 on cpu) · 2 pool(s), 1 sidecar(s) · cpu, \
             cuda · 1 unmeasured · budget 8192 MiB, over"
        );
        assert_eq!(VramSummary::default().describe(), "0 MiB estimated · 0 pool(s), 0 sidecar(s)");
    }
}
