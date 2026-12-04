// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.ensemble` (§15.1 row 33): `SilkEnsembleNode`, form **D**.
//!
//! Up to three wired classifier models asked as one verdict — first answer wins,
//! consensus of everybody, or a cascade that stops when confident — with an
//! optional judge fallback when no decision member answered. Downstream nothing
//! changes: the output is a `silk_classifier`, so a Classifier node's gate,
//! hooks and tool take it as they take a member's.
//!
//! ## The wire, and why it is a description
//!
//! Python's output was an `EnsembleHandle` (a live `EnsembleClassifier` behind
//! `for_run` + `spec`). A wire may not carry that (§5.1), so this kernel emits
//! §5.1's `ClassifierSpec` shape, which is the same five keys a run needs:
//!
//! | key | what it is |
//! |---|---|
//! | `chain` | the wired members' handles, in slot order — the backends, in order |
//! | `spec` | `{"kind": "ensemble"}` and the node's own rows: policy, agreement, mode, bands, tool_calls_per_run |
//! | `bands` | the calibration rows, by model id (the same map `spec.bands` holds) |
//! | `thresholds` | `{"agreement": <the row>}` |
//! | `meter` | the counters a run fills: calls, failures, cost_usd, by_purpose |
//! | `judge` | the judge fallback's handle, or `null` |
//! | `members` | the slots that answered, `["a"]`, `["a", "b"]`, … |
//!
//! `stats` is Python's dict with the counters a kernel cannot have run yet at
//! zero: a describe is not an ensemble that has answered anything.
//!
//! ## What is ported, and what a member is
//!
//! Python's `decision_member` accepts a handle with `backend: systemone` and
//! either a pool (a local Classifier Loader) or a URL (a hosted Jev Loader), and
//! names it `local/<file stem>` for a pool and by its model id for a host. Bands
//! are calibrated per *model id*, which is why the ids are what `stats.calibrated`
//! reports. `spec_from_inputs` reads a bands row through Pydantic and skips one
//! that does not validate (`the table marks it; skip here`); here a row that is
//! not a JSON object is skipped the same way.

use serde_json::{json, Map, Value};
use silk_models::ModelHandle;

use crate::kernel::{NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::registry::KindEntry;

use super::file_path;
use super::model_wire;
use super::parse_declaration;
use crate::migrate::ensemble as migrate;

/// The kind's declaration (`declarations/silk.ensemble.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.ensemble.json");

/// The member slots, in the order they are asked (`MEMBER_PORTS`).
pub const MEMBER_PORTS: &[(&str, &str)] =
    &[("a", "classifier_a"), ("b", "classifier_b"), ("c", "classifier_c")];

/// The policies the Policy row offers, in form order.
pub const POLICIES: &[&str] = &["first", "consensus", "cascade"];

/// The modes the Mode row offers, in form order.
pub const MODES: &[&str] = &["off", "shadow", "live"];

/// `silk.ensemble`'s registry entry.
pub const ENTRY: KindEntry = KindEntry {
    id: "silk.ensemble",
    declaration: DECLARATION,
    make: new_kernel,
    migrate: migrate_state,
    supersedes: &["SilkEnsembleNode"],
    dropped_ports: &[],
    renamed_ports: &[],
};

/// A new `silk.ensemble` kernel.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(EnsembleKernel)
}

/// §18's V6 migration for this kind, in `migrate::ensemble`.
pub fn migrate_state(from_version: u32, state: Value) -> Value {
    migrate::migrate_state(from_version, &state)
}

/// A wired member: its bands id and the handle that travels on the chain.
#[derive(Clone, Debug, PartialEq)]
pub struct Member {
    /// The slot's label, `a`, `b` or `c`.
    pub slot: &'static str,
    /// The bands id: `local/<file stem>` for a pool, the model id for a host.
    pub id: String,
    /// The handle as it arrived, which is what the chain carries.
    pub handle: Value,
}

/// A wired handle as a member, or `None` when it is not a classifier model.
///
/// Python's `decision_member`: `backend: systemone`, and then either a pool (a
/// local decision model) or a URL (a hosted one). A chat handle on the wrong
/// port is refused by the port type on the canvas; this only meets `None` and a
/// hand-built map.
pub fn member(slot: &'static str, handle: Option<&Value>) -> Option<Member> {
    let handle = handle?;
    let map = handle.as_object()?;
    if map.get("backend").and_then(Value::as_str) != Some("systemone") {
        return None;
    }
    if map.get("pool").is_some_and(|pool| !pool.is_null()) {
        let path = map.get("model_path").and_then(Value::as_str).unwrap_or("");
        let id = if path.is_empty() {
            "local/decision".to_string()
        } else {
            format!("local/{}", file_path::stem(std::path::Path::new(path)))
        };
        return Some(Member { slot, id, handle: handle.clone() });
    }
    let url = map.get("url").and_then(Value::as_str).unwrap_or("").trim();
    if url.is_empty() {
        return None;
    }
    let id = match map.get("model").and_then(Value::as_str).map(str::trim) {
        Some(model) if !model.is_empty() => model.to_string(),
        _ => "systemone/1".to_string(),
    };
    Some(Member { slot, id, handle: handle.clone() })
}

/// The judge fallback's bands id: `local/<file stem>`, because bands are
/// calibrated per judge *file* (Python's `judge_model_id`).
pub fn judge_id(judge: &ModelHandle) -> String {
    match model_wire::model_path(judge).map(file_path::stem) {
        Some(stem) if !stem.is_empty() => format!("local/{stem}"),
        _ => "local/judge".to_string(),
    }
}

/// The judge fallback, when one is wired and this mode may use it.
///
/// Python kept only a `model_handle` whose backend is `gguf` — the local file it
/// can score with — which is a `Pool` route here, and dropped it in `off` mode,
/// where nothing is consulted.
fn judge(inputs: &PortValues, mode: &str) -> Option<ModelHandle> {
    let handle = inputs.get("judge_model").and_then(model_wire::from_value)?;
    if mode == "off" || !model_wire::is_local_pool(&handle) {
        return None;
    }
    Some(handle)
}

/// The node's own rows as the `silk_classifier`'s `spec`.
///
/// `policy`, `agreement`, `mode` and `tool_calls_per_run` come from the wires
/// with the form's defaults, and `bands` is the calibration map with every row
/// that is not a map dropped (`spec_from_inputs`'s "the table marks it; skip
/// here").
fn spec(inputs: &PortValues) -> Map<String, Value> {
    let mut spec = Map::new();
    spec.insert("kind".to_string(), json!("ensemble"));
    let policy = {
        let read = inputs.get("policy").and_then(Value::as_str).unwrap_or("").to_string();
        if POLICIES.contains(&read.as_str()) {
            read
        } else {
            "cascade".to_string()
        }
    };
    spec.insert("policy".to_string(), json!(policy));
    let agreement = match inputs.get("agreement") {
        Some(Value::Number(number)) => number.as_f64().unwrap_or(0.7),
        Some(Value::String(text)) => text.parse().unwrap_or(0.7),
        _ => 0.7,
    };
    spec.insert("agreement".to_string(), json!(agreement.clamp(0.0, 1.0)));
    let mode = {
        let read = inputs.get("mode").and_then(Value::as_str).unwrap_or("").to_string();
        if MODES.contains(&read.as_str()) {
            read
        } else {
            "shadow".to_string()
        }
    };
    spec.insert("mode".to_string(), json!(mode));
    let mut bands = Map::new();
    if let Some(Value::Object(rows)) = inputs.get("bands") {
        for (model, row) in rows {
            if row.is_object() {
                bands.insert(model.clone(), row.clone());
            }
        }
    }
    spec.insert("bands".to_string(), Value::Object(bands));
    let calls = match inputs.get("tool_calls_per_run") {
        Some(Value::Number(number)) => number.as_i64().unwrap_or(100),
        Some(Value::String(text)) => text.parse().unwrap_or(100),
        _ => 100,
    };
    spec.insert("tool_calls_per_run".to_string(), json!(calls));
    spec
}

/// The `silk_classifier` handle one ensemble describes.
pub fn handle(spec: &Map<String, Value>, members: &[Member], judge: Option<&ModelHandle>) -> Value {
    let agreement = spec.get("agreement").cloned().unwrap_or(json!(0.7));
    json!({
        "chain": members.iter().map(|member| member.handle.clone()).collect::<Vec<Value>>(),
        "spec": Value::Object(spec.clone()),
        "bands": spec.get("bands").cloned().unwrap_or_else(|| json!({})),
        "thresholds": json!({"agreement": agreement}),
        "meter": json!({"calls": 0, "failures": 0, "cost_usd": 0.0, "by_purpose": {}}),
        "judge": judge.map(model_wire::to_value).unwrap_or(Value::Null),
        "members": members.iter().map(|member| member.slot).collect::<Vec<&str>>(),
    })
}

/// The `stats` value: Python's dict, with the counters of an ensemble that has
/// not been asked anything yet.
pub fn stats(spec: &Map<String, Value>, members: &[Member]) -> Value {
    let mut calibrated: Vec<&String> =
        spec.get("bands").and_then(Value::as_object).map(|bands| bands.keys().collect()).unwrap_or_default();
    calibrated.sort();
    json!({
        "mode": spec.get("mode").cloned().unwrap_or(json!("shadow")),
        "policy": spec.get("policy").cloned().unwrap_or(json!("cascade")),
        "members": members.iter().map(|member| member.slot).collect::<Vec<&str>>(),
        "models": members.iter().map(|member| member.id.clone()).collect::<Vec<String>>(),
        "calibrated": calibrated,
        "calls": 0,
        "failures": 0,
        "cost_usd": 0.0,
        "by_purpose": {},
    })
}

/// The status line: the policy, the members and how many ids are calibrated.
pub fn status(spec: &Map<String, Value>, members: &[Member], judge: Option<&ModelHandle>) -> String {
    let mut labels: Vec<String> = members.iter().map(|member| member.slot.to_string()).collect();
    if labels.is_empty() {
        labels.push("nobody wired".to_string());
    }
    if judge.is_some() {
        labels.push("judge fallback".to_string());
    }
    format!(
        "Ensemble ({}, agreement {}): {}  ·  {} calibrated id(s)",
        spec.get("policy").and_then(Value::as_str).unwrap_or("cascade"),
        spec.get("agreement").and_then(Value::as_f64).unwrap_or(0.7),
        labels.join(", "),
        spec.get("bands").and_then(Value::as_object).map(Map::len).unwrap_or(0),
    )
}

/// The `silk.ensemble` kernel.
#[derive(Debug, Default)]
pub struct EnsembleKernel;

impl SilkKernel for EnsembleKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let spec = spec(inputs);
        let members: Vec<Member> =
            MEMBER_PORTS.iter().filter_map(|(slot, port)| member(slot, inputs.get(port))).collect();
        let mode = spec.get("mode").and_then(Value::as_str).unwrap_or("shadow");
        let judge = judge(inputs, mode);
        cx.display("status", json!(status(&spec, &members, judge.as_ref())));
        Ok(Outputs::new()
            .with("classifier", handle(&spec, &members, judge.as_ref()))
            .with("stats", stats(&spec, &members)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ports;
    use crate::sinks::RecordingSink;

    fn local(id: &str) -> Value {
        json!({
            "backend": "systemone", "role": "decision",
            "pool": format!("gguf:{id}"), "model_path": format!("C:/models/{id}.gguf"),
        })
    }

    fn hosted() -> Value {
        json!({
            "backend": "systemone", "role": "decision", "model": "jev/jev-1.13.0",
            "url": "https://jev.example/v1", "credential": "JEV_API_KEY", "egress": true,
        })
    }

    fn compute(inputs: PortValues) -> (Outputs, String) {
        let mut sink = RecordingSink::new();
        let outputs = {
            let mut cx = SilkCx::detached("uid-ensemble", &mut sink);
            EnsembleKernel.compute(&inputs, &mut cx).expect("an ensemble is never an error")
        };
        let status = sink.last_display("status").and_then(Value::as_str).unwrap_or("").to_string();
        (outputs, status)
    }

    #[test]
    fn two_members_are_one_classifier_by_policy() {
        let inputs = PortValues::new()
            .with("classifier_a", local("laya-3b"))
            .with("classifier_b", hosted())
            .with("policy", "consensus")
            .with("agreement", 0.8)
            .with("mode", "live");
        let (outputs, status) = compute(inputs);
        let classifier = outputs.get("classifier").expect("classifier");
        assert_eq!(classifier["chain"].as_array().unwrap().len(), 2);
        assert_eq!(classifier["spec"]["kind"], "ensemble");
        assert_eq!(classifier["spec"]["policy"], "consensus");
        assert_eq!(classifier["thresholds"]["agreement"], 0.8);
        assert_eq!(classifier["members"], json!(["a", "b"]));
        assert_eq!(classifier["judge"], Value::Null);
        assert_eq!(classifier["meter"]["calls"], 0);
        ports::validate("silk_classifier", classifier).expect("a silk_classifier");
        assert_eq!(status, "Ensemble (consensus, agreement 0.8): a, b  ·  0 calibrated id(s)");
    }

    #[test]
    fn a_member_is_named_the_way_bands_are_calibrated() {
        assert_eq!(member("a", Some(&local("laya-3b"))).unwrap().id, "local/laya-3b");
        assert_eq!(member("b", Some(&hosted())).unwrap().id, "jev/jev-1.13.0");
        // Not a classifier model: a chat handle, an empty map, the unwired port.
        assert!(member("a", Some(&json!({"backend": "gguf", "pool": "gguf:x"}))).is_none());
        assert!(member("a", Some(&json!({"backend": "systemone"}))).is_none());
        assert!(member("a", Some(&json!({}))).is_none());
        assert!(member("a", None).is_none());
    }

    /// A local file, as the GGUF Loader writes one: the judge it can score with.
    fn judge_handle() -> ModelHandle {
        model_wire::pool("gguf:judge", Some(std::path::Path::new("C:/models/qwen3-8b.gguf")))
    }

    #[test]
    fn the_judge_fallback_is_a_local_pool_and_never_in_off_mode() {
        let judge = model_wire::to_value(&judge_handle());
        let inputs =
            PortValues::new().with("classifier_a", local("laya-3b")).with("judge_model", judge.clone());
        let (outputs, status) = compute(inputs);
        assert_eq!(
            outputs.get("classifier").unwrap()["judge"]["route"]["model_path"],
            "C:/models/qwen3-8b.gguf"
        );
        assert!(status.ends_with("a, judge fallback  ·  0 calibrated id(s)"), "{status}");
        assert_eq!(judge_id(&judge_handle()), "local/qwen3-8b");
        // `off`: the ensemble is never consulted, so the fallback is dropped.
        let (outputs, status) = compute(
            PortValues::new()
                .with("classifier_a", local("laya-3b"))
                .with("judge_model", judge)
                .with("mode", "off"),
        );
        assert_eq!(outputs.get("classifier").unwrap()["judge"], Value::Null);
        assert_eq!(status, "Ensemble (cascade, agreement 0.7): a  ·  0 calibrated id(s)");
    }

    #[test]
    fn a_judge_that_is_not_a_local_file_is_no_fallback() {
        // A hosted model cannot score a local judge's bands.
        let remote = model_wire::to_value(&model_wire::endpoint("openrouter", "https://x/v1", "m"));
        let (outputs, status) =
            compute(PortValues::new().with("classifier_a", local("laya-3b")).with("judge_model", remote));
        assert_eq!(outputs.get("classifier").unwrap()["judge"], Value::Null);
        assert!(!status.contains("judge fallback"), "{status}");
        // And neither is the shape Python wrote.
        let (outputs, _status) = compute(
            PortValues::new()
                .with("classifier_a", local("laya-3b"))
                .with("judge_model", json!({"backend": "gguf", "pool": "gguf:judge"})),
        );
        assert_eq!(outputs.get("classifier").unwrap()["judge"], Value::Null);
    }

    #[test]
    fn the_bands_map_keeps_the_rows_that_are_maps_and_counts_them() {
        let bands = json!({
            "local/laya-3b": {"low": 0.2, "high": 0.8},
            "jev/jev-1.13.0": {"low": 0.3, "high": 0.9},
            "local/nonsense": "not a row",
        });
        let (outputs, status) =
            compute(PortValues::new().with("classifier_a", local("laya-3b")).with("bands", bands));
        let classifier = outputs.get("classifier").unwrap();
        assert_eq!(classifier["bands"].as_object().unwrap().len(), 2, "the junk row is skipped");
        assert_eq!(classifier["spec"]["bands"]["local/laya-3b"]["high"], 0.8);
        assert_eq!(outputs.get("stats").unwrap()["calibrated"], json!(["jev/jev-1.13.0", "local/laya-3b"]));
        assert!(status.ends_with("2 calibrated id(s)"), "{status}");
    }

    #[test]
    fn the_rows_fall_back_to_the_forms_defaults() {
        let spec =
            spec(&PortValues::new().with("policy", "telepathy").with("mode", "").with("agreement", 2.0));
        assert_eq!(spec["policy"], "cascade");
        assert_eq!(spec["mode"], "shadow");
        assert_eq!(spec["agreement"], 1.0, "clamped to the row's range");
        assert_eq!(spec["tool_calls_per_run"], 100);
        let (outputs, status) = compute(PortValues::new());
        assert_eq!(outputs.get("classifier").unwrap()["chain"], json!([]));
        assert_eq!(status, "Ensemble (cascade, agreement 0.7): nobody wired  ·  0 calibrated id(s)");
    }

    #[test]
    fn the_stats_say_what_the_ensemble_is_not_what_it_did() {
        let (outputs, _status) = compute(PortValues::new().with("classifier_b", hosted()));
        let stats = outputs.get("stats").unwrap();
        assert_eq!(stats["mode"], "shadow");
        assert_eq!(stats["members"], json!(["b"]));
        assert_eq!(stats["models"], json!(["jev/jev-1.13.0"]));
        assert_eq!(stats["calls"], 0);
        assert_eq!(stats["cost_usd"], 0.0);
    }

    #[test]
    fn the_declaration_is_the_one_the_registry_publishes() {
        let declaration = EnsembleKernel::declaration();
        assert_eq!(declaration["kind"], "silk.ensemble");
        assert_eq!(declaration["meta"]["supersedes"][0], "SilkEnsembleNode");
        assert_eq!(declaration["state"]["api"], 2);
    }
}
