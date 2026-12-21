// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.vram_manager` (§20, M8): form **D** — a declaration and a kernel.
//!
//! One node that answers the two questions M8 is about:
//!
//! * **what does each sidecar hold, and where is it?** Every `llama-server`
//!   pool, every plugin host (`embroider`, `bobine-plugin`) and every `okf serve`
//!   owner, with its
//!   pid, its device and the MiB it is estimated to need — the same numbers
//!   [`RuntimeStatus`] reports, because they *are* that snapshot;
//! * **what should happen to it?** Nothing, unless a person says so: observe,
//!   pin on the GPU, demote to the CPU, or mark evictable and hold a ceiling.
//!
//! ## Why the inputs are handles
//!
//! A target is named the way its manager names it: `gguf:<stem>` for a pool
//! (`silk.gguf_loader`'s handle carries it), `onnx:<device>` for a host (an
//! ONNX loader's handle carries the device it asked for). Wiring the loader in
//! is therefore the whole of "decide about *that* model": an empty input means
//! nobody was named, and the node reports the machine rather than guessing.
//!
//! ## Observe is not a placement
//!
//! [`VramPolicy::Default`] — what `observe` records — is the absence of a
//! decision, so this node's default state changes nothing at all: every loader
//! keeps the placement it was written for, which is M8's first rule and the
//! reason a fresh canvas can be dropped on a running graph without moving a
//! model. A policy is only carried out when the mode asks for one, and even
//! then the *work* is `SilkRuntime`'s: a demote is its relaunch, an evict is
//! its eject, and the answer comes back as rows this node shows.
//!
//! ## Two buttons, two meanings
//!
//! `btn_enforce` is the only thing that stops a model on purpose, and it asks
//! for one more evaluation ([`ActionOutcome::Reevaluate`]) the way `silk.gguf_loader`'s
//! Load does: the click carries no inputs, and the budget and the policies are
//! controls and ports. `btn_refresh` reads the numbers again.

use std::time::Duration;

use serde_json::{json, Map, Value};
use silk_runtime::{RuntimeStatus, VramAction, VramActionRow, VramBudgetReport, VramPolicy, VramPolicyEntry};

use crate::kernel::{ActionOutcome, NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::registry::KindEntry;

use super::controls;
use super::model_wire;
use super::parse_declaration;

/// The kind's declaration (`declarations/silk.vram_manager.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.vram_manager.json");

/// What a display field shows before anything has been read.
pub const NOTHING: &str = "—";

/// The three control names, as the declaration spells them.
pub const BUDGET: &str = "vram_budget_mb";
pub const MODE: &str = "policy_mode";
pub const AUTO_ENFORCE: &str = "auto_enforce";

/// The mode that does not decide anything (`VramPolicy::Default`).
pub const OBSERVE: &str = "observe";

/// The two action controls.
pub const ENFORCE: &str = "btn_enforce";
pub const REFRESH: &str = "btn_refresh";

/// How long a read waits for the runtime's snapshot. It is a channel round
/// trip to managers that answer from memory.
pub const ASK_TIMEOUT: Duration = Duration::from_secs(10);

/// How long a policy that restarts a pool may take: `--n-gpu-layers` is a
/// relaunch, and a 30 GB model off a slow disk is minutes (D3's ready bound is
/// 180 s, and the eject before it has its own 10 s grace).
pub const APPLY_TIMEOUT: Duration = Duration::from_secs(240);

/// How long one enforcement may take. It demotes and ejects at most as many
/// pools as there are, each with a stop and a start.
pub const ENFORCE_TIMEOUT: Duration = Duration::from_secs(600);

/// What a wait names, in its own errors.
pub const WHAT: &str = "reading Silk's VRAM telemetry";
pub const WHAT_APPLY: &str = "applying a VRAM policy";
pub const WHAT_ENFORCE: &str = "enforcing a VRAM budget";

/// `silk.vram_manager`'s registry entry.
pub const ENTRY: KindEntry =
    KindEntry { id: "silk.vram_manager", declaration: DECLARATION, make: new_kernel };

/// A new `silk.vram_manager` kernel: what [`KindEntry::make`] hands a node.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(VramManagerKernel::default())
}

/// The `silk.vram_manager` kernel.
///
/// `armed` is the half of the Enforce button an action cannot carry: a button
/// gets no inputs, so the click sets this and asks for one more evaluation,
/// and the evaluation is where the budget and the policies are readable. It is
/// deliberately not saved with the node's state — a graph that is reloaded must
/// not enforce a budget nobody asked for again.
#[derive(Debug, Default)]
pub struct VramManagerKernel {
    armed: bool,
}

impl SilkKernel for VramManagerKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let budget_mb = controls::int(inputs, BUDGET, 0)?;
        if budget_mb < 0 {
            return Err(NodeError::new(format!("'{BUDGET}' cannot be negative, got {budget_mb}")));
        }
        let budget_mb = budget_mb as u64;
        let mode = controls::text_trimmed(inputs, MODE, OBSERVE)?;
        let auto = controls::flag(inputs, AUTO_ENFORCE, false)?;
        let armed = std::mem::take(&mut self.armed);
        let Some(policy) = VramPolicy::parse(&mode) else {
            return Err(NodeError::new(format!(
                "'{MODE}' is '{mode}', which is not one of observe, pin_gpu, demote_cpu, evict_lru"
            )));
        };
        let targets = wired_targets(inputs);

        let Some(runtime) = cx.runtime_arc().cloned() else {
            // §5: the numbers live in the runtime, so a node without one has
            // nothing to report and says that rather than showing zeroes.
            show_absent(
                cx,
                "No runtime: VRAM belongs to Silk's own process, and this node was computed without one.",
            );
            return Ok(empty_outputs());
        };

        // 1. the decision a person picked, on every wired target — and the
        //    work it implies (a demote is a relaunch), which the runtime owns.
        let mut decisions: Vec<VramActionRow> = Vec::new();
        if policy != VramPolicy::Default {
            for target in &targets {
                runtime.set_vram_policy(target.clone(), policy);
                let wanted = target.clone();
                let runtime_for_apply = runtime.clone();
                let applied = cx.wait(WHAT_APPLY, APPLY_TIMEOUT, async move {
                    runtime_for_apply.apply_vram_policy(&wanted).await
                })?;
                match applied {
                    Ok(row) => decisions.push(row),
                    Err(error) => decisions.push(refused(target, error)),
                }
            }
        }

        // 2. the budget, when it was asked for: the button, or `auto_enforce`
        //    with a ceiling that means something.
        let enforce = armed || (auto && budget_mb > 0);
        let mut enforced: Option<VramBudgetReport> = None;
        if enforce {
            let ceiling = if budget_mb > 0 { Some(budget_mb) } else { None };
            let runtime_for_budget = runtime.clone();
            enforced = Some(cx.wait(WHAT_ENFORCE, ENFORCE_TIMEOUT, async move {
                runtime_for_budget.enforce_vram_budget(ceiling).await
            })?);
        }

        // 3. the numbers themselves, read last so they include what was done.
        let status = {
            let runtime_for_status = runtime.clone();
            cx.wait(WHAT, ASK_TIMEOUT, async move { runtime_for_status.status().await })?
        };
        let policies = runtime.vram_policies();
        let report = report_value(&status, &policies, enforced.as_ref(), &decisions, budget_mb, &targets);
        cx.display("display_summary", json!(summary_line(&status, enforced.as_ref(), &mode)));
        cx.display("display_sidecars", json!(sidecar_lines(&status)));
        Ok(Outputs::new().with("vram_report", report).with("total_vram_mb", json!(status.vram.estimated_mb)))
    }

    fn on_action(&mut self, action: &str, _cx: &mut SilkCx<'_>) -> Result<ActionOutcome, NodeError> {
        match action {
            // A button gets no inputs: the click arms the enforcement and the
            // evaluation it asks for is where the budget is read.
            ENFORCE => {
                self.armed = true;
                Ok(ActionOutcome::Reevaluate)
            }
            // One more evaluation, exactly like `silk.pool_monitor`'s Refresh.
            REFRESH => Ok(ActionOutcome::Reevaluate),
            _ => Ok(ActionOutcome::Continue),
        }
    }
}

/// What a node without a runtime answers: a null report and no MiB, which is
/// the truth rather than a zero measurement.
fn empty_outputs() -> Outputs {
    Outputs::new().with("vram_report", Value::Null).with("total_vram_mb", json!(0))
}

/// Both displays back to the em dash, plus the one line saying why.
fn show_absent(cx: &mut SilkCx<'_>, why: &str) {
    cx.display("display_sidecars", json!(NOTHING));
    cx.display("display_summary", json!(why));
}

/// The policy's action, when it failed: kept in the report rather than raised,
/// because one target that could not move must not lose the other rows.
fn refused(target: &str, error: String) -> VramActionRow {
    VramActionRow {
        target: target.to_string(),
        action: VramAction::Keep,
        device_before: "unknown".to_string(),
        device_after: "unknown".to_string(),
        freed_mb: 0,
        detail: error,
    }
}

/// The targets the wires name, in the order the declaration lists them.
///
/// A pool's id is its handle's (`gguf:<stem>`); an ONNX handle names the device
/// its loader asked for, which is `onnx:<device>` — and `auto` is not a device a
/// sidecar is ever filed under, so an `auto` handle names nothing and is not
/// guessed at.
pub fn wired_targets(inputs: &PortValues) -> Vec<String> {
    let mut targets: Vec<String> = Vec::new();
    if let Some(pool) = inputs
        .get("model_obj")
        .and_then(model_wire::from_value)
        .and_then(|handle| model_wire::pool_member(&handle))
        .and_then(|member| member.pool_id().map(|id| id.to_string()))
    {
        targets.push(pool);
    }
    for port in ["embedder", "reranker", "classifier"] {
        let Some(handle) = inputs.get(port) else { continue };
        let device = handle
            .get("device")
            .and_then(Value::as_str)
            .or_else(|| handle.get("pool").and_then(|lease| lease.get("device")).and_then(Value::as_str))
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();
        if device.is_empty() || device == "auto" {
            continue;
        }
        // `gpu` is the same request as `cuda` on a host that resolves it.
        let device = if device == "gpu" { "cuda".to_string() } else { device };
        let target = format!("onnx:{device}");
        if !targets.contains(&target) {
            targets.push(target);
        }
    }
    targets
}

/// The `vram_report` map: what the snapshot says, what a person decided, and
/// what the last enforcement did.
pub fn report_value(
    status: &RuntimeStatus,
    policies: &[VramPolicyEntry],
    enforced: Option<&VramBudgetReport>,
    decisions: &[VramActionRow],
    budget_mb: u64,
    wired: &[String],
) -> Value {
    let pools: Vec<Value> = status
        .models
        .iter()
        .map(|pool| {
            json!({
                "target": pool.id,
                "model": pool.model,
                "state": pool.state,
                "device": pool.device,
                "pid": pool.pid,
                "gpu_layers": pool.gpu_layers,
                "estimated_vram_mb": pool.estimated_vram_mb,
                "in_flight": pool.in_flight,
                "policy": pool.vram_policy,
            })
        })
        .collect();
    let onnx: Vec<Value> = status
        .onnx
        .iter()
        .map(|sidecar| {
            json!({
                "target": sidecar_target(sidecar),
                "device": sidecar.device,
                "url": sidecar.url,
                "pid": sidecar.pid,
                "state": sidecar.state,
                "leases": sidecar.leases,
                "estimated_vram_mb": sidecar.estimated_vram_mb,
                "policy": sidecar.vram_policy,
            })
        })
        .collect();
    let okf: Vec<Value> = status
        .okf
        .iter()
        .map(|daemon| {
            json!({
                "target": format!("okf:{}", daemon.db),
                "db": daemon.db,
                "url": daemon.url,
                "pid": daemon.pid,
                "owned": daemon.owned,
                "estimated_vram_mb": daemon.estimated_vram_mb,
                "policy": daemon.vram_policy,
            })
        })
        .collect();
    let decisions_json: Vec<Value> = decisions.iter().map(action_json).collect();
    let mut report = Map::new();
    report.insert("budget_mb".into(), json!(status.vram.budget_mb));
    report.insert("control_budget_mb".into(), json!(budget_mb));
    report.insert("used_mb".into(), json!(status.vram.estimated_mb));
    report.insert("total_vram_mb".into(), json!(status.vram.estimated_mb));
    report.insert("gpu_mb".into(), json!(status.vram.gpu_mb));
    report.insert("cpu_mb".into(), json!(status.vram.cpu_mb));
    report.insert("over_budget".into(), json!(status.vram.over_budget));
    report.insert("devices".into(), json!(status.vram.devices));
    report.insert("unmeasured".into(), json!(status.vram.unmeasured));
    report.insert("pools".into(), Value::Array(pools));
    report.insert("onnx".into(), Value::Array(onnx));
    report.insert("okf".into(), Value::Array(okf));
    report.insert("wired".into(), json!(wired));
    report.insert(
        "policies".into(),
        Value::Array(
            policies
                .iter()
                .map(|entry| {
                    json!({
                        "target": entry.target,
                        "policy": entry.policy.as_str(),
                        "device": entry.device,
                        "estimated_vram_mb": entry.estimated_vram_mb,
                    })
                })
                .collect(),
        ),
    );
    report.insert("decisions".into(), Value::Array(decisions_json));
    report.insert(
        "enforced".into(),
        match enforced {
            Some(report) => json!({
                "budget_mb": report.budget_mb,
                "used_mb": report.used_mb,
                "over_budget": report.over_budget,
                "changed": report.changed(),
                "actions": report.actions.iter().map(action_json).collect::<Vec<Value>>(),
                "pinned": report.pinned,
                "unmeasured": report.unmeasured,
                "note": report.note,
            }),
            None => Value::Null,
        },
    );
    report.insert("summary".into(), json!(status.vram.describe()));
    report.insert("note".into(), json!(report_note(status, enforced)));
    Value::Object(report)
}

/// One action row, as the report and the wire spell it.
fn action_json(row: &VramActionRow) -> Value {
    json!({
        "target": row.target,
        "action": row.action.as_str(),
        "device_before": row.device_before,
        "device_after": row.device_after,
        "freed_mb": row.freed_mb,
        "detail": row.detail,
    })
}

/// The one sentence the report ends with: what is running, and what happened.
fn report_note(status: &RuntimeStatus, enforced: Option<&VramBudgetReport>) -> String {
    let mut text = status.vram.describe();
    let count = status.models.len() + status.onnx.len() + status.okf.len();
    if count == 0 {
        text.push_str(" · nothing is running: no pool and no sidecar is up");
    }
    if let Some(enforced) = enforced {
        text.push_str(&format!(" · {}", enforced.note));
    }
    text
}

/// `display_summary`: the mode a person picked, then the totals.
fn summary_line(status: &RuntimeStatus, enforced: Option<&VramBudgetReport>, mode: &str) -> String {
    let mut text = format!("{mode}  ·  {}", status.vram.describe());
    if let Some(enforced) = enforced {
        text.push_str(&format!("  ·  {}", enforced.note));
    }
    text
}

/// `display_sidecars`: one line per sidecar, device and MiB first.
///
/// A target nothing measured says `unmeasured`, never `0 MiB`: the two are
/// opposite answers and only one of them is a model that fits.
pub fn sidecar_lines(status: &RuntimeStatus) -> String {
    let mut lines: Vec<String> = Vec::new();
    for pool in &status.models {
        lines.push(format!(
            "{} · {} · {} · pid {} · {} · {}",
            pool.id,
            pool.device,
            measured(pool.estimated_vram_mb),
            pool.pid.map(|pid| pid.to_string()).unwrap_or_else(|| NOTHING.to_string()),
            pool.vram_policy,
            pool.state
        ));
    }
    for sidecar in &status.onnx {
        lines.push(format!(
            "{} · {} · {} · pid {} · {} · {}",
            sidecar_target(sidecar),
            sidecar.device,
            measured(sidecar.estimated_vram_mb),
            sidecar.pid.map(|pid| pid.to_string()).unwrap_or_else(|| NOTHING.to_string()),
            sidecar.vram_policy,
            sidecar.state
        ));
    }
    for daemon in &status.okf {
        lines.push(format!(
            "okf:{} · cpu · {} · pid {} · {} · {}",
            daemon.db,
            measured(daemon.estimated_vram_mb),
            daemon.pid.map(|pid| pid.to_string()).unwrap_or_else(|| NOTHING.to_string()),
            daemon.vram_policy,
            if daemon.owned { "started by Silk" } else { "found live" }
        ));
    }
    match lines.is_empty() {
        true => NOTHING.to_string(),
        false => lines.join("\n"),
    }
}

/// The target a plugin host row is filed under: `onnx:<device>` for the
/// `embroider` model host (the name a wired ONNX handle asks for) and
/// `<plugin>:<device>` for another host such as `bobine`.
fn sidecar_target(sidecar: &silk_runtime::OnnxRow) -> String {
    if sidecar.plugin.is_empty() || sidecar.plugin == "embroider" {
        format!("onnx:{}", sidecar.device)
    } else {
        format!("{}:{}", sidecar.plugin, sidecar.device)
    }
}

/// `6144 MiB`, or `unmeasured` for a sidecar nothing reported.
fn measured(estimated_vram_mb: Option<u64>) -> String {
    match estimated_vram_mb {
        Some(mb) => format!("{mb} MiB"),
        None => "unmeasured".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sinks::RecordingSink;
    use silk_runtime::{BoundsRow, GrantsRow, McpRow, OkfRow, OnnxRow, PoolRow, ThreadsRow, ToolsRow};
    use std::sync::Arc;

    /// A runtime over a fresh temporary root: empty, which is the state M8's
    /// "places nothing" is checked against.
    fn runtime() -> (tempfile::TempDir, Arc<silk_runtime::SilkRuntime>) {
        let state = tempfile::tempdir().unwrap();
        let config = silk_runtime::RuntimeConfig::at(state.path().join("silk")).environment_only();
        let runtime = silk_runtime::SilkRuntime::builder().config(config).build().unwrap();
        (state, runtime)
    }

    fn compute(kernel: &mut VramManagerKernel, inputs: PortValues, cx: &mut SilkCx<'_>) -> Outputs {
        kernel.compute(&inputs, cx).expect("a VRAM manager read")
    }

    #[test]
    fn a_node_without_a_runtime_reports_nothing_and_says_why() {
        let mut sink = RecordingSink::new();
        let outputs = {
            let mut cx = SilkCx::detached("uid-vram", &mut sink);
            compute(&mut VramManagerKernel::default(), PortValues::new(), &mut cx)
        };
        assert!(outputs.get("vram_report").is_some_and(Value::is_null));
        assert_eq!(outputs.get("total_vram_mb"), Some(&json!(0)));
        assert_eq!(sink.last_display("display_sidecars"), Some(&json!(NOTHING)));
        assert!(sink
            .last_display("display_summary")
            .and_then(Value::as_str)
            .is_some_and(|text| text.contains("computed without one")));
    }

    #[test]
    fn a_mode_that_is_not_a_policy_is_refused_by_name() {
        let mut sink = RecordingSink::new();
        let error = {
            let mut cx = SilkCx::detached("uid-vram", &mut sink);
            VramManagerKernel::default()
                .compute(&PortValues::new().with(MODE, "shrink"), &mut cx)
                .unwrap_err()
        };
        assert_eq!(
            error.message,
            "'policy_mode' is 'shrink', which is not one of observe, pin_gpu, demote_cpu, evict_lru"
        );
    }

    #[test]
    fn a_negative_budget_is_refused_rather_than_read_as_none() {
        let mut sink = RecordingSink::new();
        let mut cx = SilkCx::detached("uid-vram", &mut sink);
        let error =
            VramManagerKernel::default().compute(&PortValues::new().with(BUDGET, -8), &mut cx).unwrap_err();
        assert_eq!(error.message, "'vram_budget_mb' cannot be negative, got -8");
    }

    #[test]
    fn observe_reads_the_machine_and_decides_nothing() {
        let (state, runtime) = runtime();
        let mut sink = RecordingSink::new();
        let (report, displays) = {
            let mut cx = SilkCx::new(&runtime, "uid-vram", &mut sink);
            let outputs = compute(&mut VramManagerKernel::default(), PortValues::new(), &mut cx);
            (outputs.get("vram_report").cloned().unwrap(), sink.frames().len())
        };
        assert!(displays > 0, "the two displays are written");
        assert!(report.is_object(), "{report:?}");
        assert_eq!(report["used_mb"], json!(0));
        assert_eq!(report["total_vram_mb"], json!(0));
        assert_eq!(report["over_budget"], json!(false));
        assert_eq!(report["budget_mb"], Value::Null, "nothing set a ceiling");
        assert_eq!(report["pools"], json!([]));
        assert_eq!(report["onnx"], json!([]));
        assert_eq!(report["okf"], json!([]));
        assert_eq!(report["policies"], json!([]), "observe writes no policy");
        assert_eq!(report["wired"], json!([]));
        assert_eq!(report["enforced"], Value::Null, "nothing was enforced");
        assert!(runtime.vram_policies().is_empty(), "and the runtime says so too");
        assert!(report["note"].as_str().is_some_and(|note| note.contains("nothing is running")));
        drop(state);
        let report = runtime.shutdown_blocking().expect("the teardown runs outside a runtime");
        assert!(report.unfinished().is_empty(), "{}", report.describe());
    }

    #[test]
    fn a_mode_is_a_decision_on_every_wired_target() {
        let (state, runtime) = runtime();
        let mut sink = RecordingSink::new();
        {
            let mut cx = SilkCx::new(&runtime, "uid-vram", &mut sink);
            let inputs = PortValues::new()
                .with("model_obj", model_wire::to_value(&model_wire::pool("gguf:qwen3-8b", None)))
                .with(MODE, "evict_lru");
            let outputs = compute(&mut VramManagerKernel::default(), inputs, &mut cx);
            // A policy is recorded for the wired pool, even though nothing is
            // running under the id to move.
            let report = outputs.get("vram_report").cloned().unwrap();
            assert_eq!(report["wired"], json!(["gguf:qwen3-8b"]));
            assert_eq!(report["decisions"][0]["action"], "keep");
            assert_eq!(report["policies"][0]["target"], "gguf:qwen3-8b");
            assert_eq!(report["policies"][0]["policy"], "evictable");
        }
        assert_eq!(runtime.vram_policies().len(), 1);
        drop(state);
        let report = runtime.shutdown_blocking().expect("the teardown runs outside a runtime");
        assert!(report.unfinished().is_empty(), "{}", report.describe());
    }

    #[test]
    fn an_onnx_handle_names_the_device_it_asked_for_and_auto_names_nothing() {
        let pool = model_wire::to_value(&model_wire::pool("gguf:qwen3-8b", None));
        let cuda = json!({"backend": "onnx", "role": "embedding", "device": "cuda"});
        let auto = json!({"backend": "onnx", "role": "embedding", "device": "auto",
                          "pool": {"device": "auto"}});
        let targets = wired_targets(
            &PortValues::new().with("model_obj", pool).with("embedder", cuda).with("reranker", auto),
        );
        assert_eq!(targets, vec!["gguf:qwen3-8b".to_string(), "onnx:cuda".to_string()]);
        // A handle that says `gpu` means the device a host resolves to.
        assert_eq!(
            wired_targets(&PortValues::new().with("classifier", json!({"device": "gpu"}))),
            vec!["onnx:cuda".to_string()]
        );
        assert!(wired_targets(&PortValues::new()).is_empty(), "nothing wired, nobody named");
    }

    #[test]
    fn the_two_buttons_ask_for_one_more_evaluation() {
        let mut sink = RecordingSink::new();
        let mut kernel = VramManagerKernel::default();
        {
            let mut cx = SilkCx::detached("uid-vram", &mut sink);
            assert_eq!(kernel.on_action(ENFORCE, &mut cx).unwrap(), ActionOutcome::Reevaluate);
            assert!(kernel.armed, "the click arms the enforcement the evaluation carries out");
            assert_eq!(kernel.on_action(REFRESH, &mut cx).unwrap(), ActionOutcome::Reevaluate);
            assert_eq!(kernel.on_action("nope", &mut cx).unwrap(), ActionOutcome::Continue);
        }
    }

    /// The panel and the report over a snapshot with a pool, a host and a graph
    /// in it: what a person reads on the canvas.
    #[test]
    fn every_sidecar_is_one_line_with_its_device_and_its_mib() {
        let status = snapshot();
        assert_eq!(
            sidecar_lines(&status),
            "gguf:qwen3-8b · cuda · 6144 MiB · pid 4242 · pin_gpu · ready\n\
             onnx:cuda · cuda · 900 MiB · pid 77 · default · ready\n\
             okf:notes.db · cpu · unmeasured · pid 9 · default · started by Silk"
        );
        let report = report_value(&status, &[], None, &[], 0, &[]);
        assert_eq!(report["used_mb"], json!(6144 + 900));
        assert_eq!(report["gpu_mb"], json!(6144 + 900));
        assert_eq!(report["cpu_mb"], json!(0));
        assert_eq!(report["pools"][0]["pid"], json!(4242));
        assert_eq!(report["pools"][0]["gpu_layers"], json!(33));
        assert_eq!(report["pools"][0]["estimated_vram_mb"], json!(6144));
        assert_eq!(report["onnx"][0]["target"], "onnx:cuda");
        assert_eq!(report["onnx"][0]["estimated_vram_mb"], json!(900));
        // A graph owner reports nothing, and says so rather than reporting 0.
        assert_eq!(report["okf"][0]["estimated_vram_mb"], Value::Null);
        assert_eq!(report["unmeasured"], json!(1));
        assert!(report["summary"].as_str().is_some_and(|summary| summary.starts_with("7044 MiB estimated")));
        // The whole map is JSON, which is what a `dict` port carries.
        assert!(report.is_object());
    }

    /// One snapshot with all three kinds of sidecar, so a display line and a
    /// report row can be read without spawning anything.
    fn snapshot() -> RuntimeStatus {
        RuntimeStatus {
            version: "0.2.1".into(),
            root: "/tmp/silk".into(),
            runs_dir: "/tmp/silk/runs".into(),
            secrets_file: None,
            shutting_down: false,
            threads: ThreadsRow { external_handle: true, worker_threads: 4, blocking_threads: 8 },
            bounds: BoundsRow { runs_ms: 1, decisions_ms: 1, mcp_ms: 1, sidecars_ms: 1, ledgers_ms: 1 },
            models: vec![PoolRow {
                id: "gguf:qwen3-8b".into(),
                model: "qwen3-8b".into(),
                url: "http://127.0.0.1:8080/v1".into(),
                state: "ready".into(),
                slots: 2,
                in_flight: 0,
                restarts: 0,
                backend: "CUDA".into(),
                pid: Some(4242),
                device: "cuda".into(),
                gpu_layers: Some(33),
                estimated_vram_mb: Some(6144),
                vram_policy: "pin_gpu".into(),
                error: None,
            }],
            onnx: vec![OnnxRow {
                plugin: "embroider".into(),
                device: "cuda".into(),
                url: "http://127.0.0.1:9000".into(),
                pid: Some(77),
                state: "ready".into(),
                leases: 1,
                engine_version: "0.17.1".into(),
                views: 2,
                estimated_vram_mb: Some(900),
                vram_policy: "default".into(),
            }],
            okf: vec![OkfRow {
                db: "notes.db".into(),
                url: "http://127.0.0.1:9100".into(),
                owned: true,
                version: None,
                contract: None,
                pid: Some(9),
                leases: Some(1),
                jobs: Some(0),
                idle_exit: Some(300.0),
                estimated_vram_mb: None,
                vram_policy: "default".into(),
            }],
            mcp: Vec::<McpRow>::new(),
            ledgers: Vec::new(),
            tools: ToolsRow {
                pins_file: "/tmp/silk/suite_pins.json".into(),
                loaded: Vec::new(),
                refused: Vec::new(),
            },
            runs: Vec::new(),
            runs_finished: 0,
            decisions: Vec::new(),
            grants: GrantsRow {
                always: Vec::new(),
                grants_file: "/tmp/silk/grants.json".into(),
                records: Vec::new(),
            },
            pins: 0,
            weave: None,
            vram: silk_runtime::VramSummary {
                estimated_mb: 6144 + 900,
                gpu_mb: 6144 + 900,
                cpu_mb: 0,
                pools: 1,
                sidecars: 2,
                devices: vec!["cuda".into()],
                pinned: 1,
                evictable: 0,
                demoted: 0,
                budget_mb: None,
                over_budget: false,
                unmeasured: 1,
            },
        }
    }

    #[test]
    fn the_declaration_is_the_one_the_registry_publishes() {
        let declaration = VramManagerKernel::declaration();
        assert_eq!(declaration["kind"], "silk.vram_manager");
        assert_eq!(ENTRY.id, "silk.vram_manager");
        assert!(declaration["meta"].get("supersedes").is_none(), "a v7 declaration aliases no V6 class");
        assert_eq!(declaration["state"]["api"], 2);
        assert_eq!(declaration["ports"]["outputs"][0]["name"], "vram_report");
        assert_eq!(declaration["ports"]["outputs"][0]["type"], "dict");
        assert_eq!(declaration["ports"]["outputs"][1]["type"], "int");
        let modes: Vec<&str> = declaration["controls"]
            .as_array()
            .unwrap()
            .iter()
            .find(|control| control["name"] == MODE)
            .and_then(|control| control["options"].as_array())
            .map(|options| options.iter().filter_map(|option| option["value"].as_str()).collect())
            .unwrap_or_default();
        assert_eq!(modes, vec!["observe", "pin_gpu", "demote_cpu", "evict_lru"]);
        assert!(
            crate::contract::violations(&declaration).is_empty(),
            "{:?}",
            crate::contract::violations(&declaration)
        );
    }
}
