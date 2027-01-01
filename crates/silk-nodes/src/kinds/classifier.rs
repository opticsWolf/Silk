// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.classifier` (§15.1 row 32): `SilkClassifierNode`, form **C**.
//!
//! A typed classifier as a graph resource (D-S8, C6): a wired classifier model
//! first (a Jev Loader or a Classifier Loader), a local judge model second, and —
//! when neither answers — the human. What the handle may *do* is decided
//! elsewhere: the ToolBox's approval policy says which calls are at `triage`, the
//! Role selects classifier hooks. Wiring decides what is possible; policy decides
//! what is allowed.
//!
//! ## The wire, and why it is a description
//!
//! Python's output was a `ClassifierHandle` (a built `ChainClassifier` behind
//! `for_run` + `spec`). A wire may not carry that (§5.1), so this kernel emits the
//! same facts, in the shape `ports::validate("silk_classifier", …)` asks for —
//! `chain` and `spec`:
//!
//! | key | what it is |
//! |---|---|
//! | `chain` | the wired models, in the order they are asked |
//! | `spec` | the node's own rows: `mode`, `egress_allowed`, `tool_calls_per_run`, `bands`, `backends` |
//! | `bands` | the calibration rows, by model id (the same map `spec.bands` holds) |
//! | `meter` | the counters a run fills: calls, failures, cost_usd, by_purpose |
//! | `judge` | the judge fallback's handle, or `null` |
//!
//! `stats` is Python's dict with the counters a describe cannot have run yet at
//! zero: a description is not a classifier that has answered anything.
//!
//! ## Two orderings worth a word
//!
//! `spec_from_inputs` listed the **judge** backend first and the decision backend
//! second, while the module's own sentence — and the ports — say "a wired
//! classifier model first, a local judge model second". A chain's order is the
//! order it is asked in, so `spec.backends` and `chain` here follow the sentence,
//! and the two agree with each other.
//!
//! ## What is not carried
//!
//! Python's `ClassifierSpec` also carried `redact`, `default_bands`,
//! `tool_items_per_call`, `cache_ttl_s`, the breaker's two rows and `key_name`.
//! None of them is a control of this node (they are the spec's own defaults), so
//! none of them is invented here: a descriptor states what the form says, and a run
//! fills in the rest from the same defaults it would use for a member.

use serde_json::{json, Map, Value};

use crate::kernel::{NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::registry::KindEntry;

use super::controls;
use super::ensemble;
use super::model_wire;
use super::parse_declaration;

/// The kind's declaration (`declarations/silk.classifier.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.classifier.json");

/// The bands id an unwired decision backend is described by (`LOCAL_DECISION_MODEL`).
pub const LOCAL_DECISION_MODEL: &str = "local/decision";

/// The bands id an unwired judge is described by (`LOCAL_JUDGE_MODEL`).
pub const LOCAL_JUDGE_MODEL: &str = "local/judge";

/// The modes the Mode row offers, in form order.
pub const MODES: &[&str] = &["off", "shadow", "live"];

/// The mode an unset row keeps: score and record, never skip (the safe default).
pub const DEFAULT_MODE: &str = "shadow";

/// The classify tool's per-run budget, from the row's own default.
pub const DEFAULT_TOOL_CALLS: i64 = 100;

/// `silk.classifier`'s registry entry.
pub const ENTRY: KindEntry = KindEntry { id: "silk.classifier", declaration: DECLARATION, make: new_kernel };

/// A new `silk.classifier` kernel: what [`KindEntry::make`] hands a node.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(ClassifierKernel)
}

/// One line of the calibration list, `model = low, high`, or `None` when it is
/// not two thresholds from 0 to 1 in order: an unreadable line must leave its
/// model uncalibrated, which asks the person, never half calibrated.
fn band(line: &str) -> Option<(String, Value)> {
    let (model, thresholds) = line.rsplit_once('=')?;
    let (low, high) = thresholds.split_once(',')?;
    let (low, high) = (low.trim().parse::<f64>().ok()?, high.trim().parse::<f64>().ok()?);
    let model = model.trim();
    let fits = !model.is_empty() && 0.0 <= low && low <= high && high <= 1.0;
    fits.then(|| (model.to_string(), json!({"low": low, "high": high})))
}

/// The calibration rows that are rows: a model id to its thresholds.
///
/// Python validated each row through `BandsConfig` and skipped one that did not
/// ("the table marks it; skip here"). A row that is not a map is that same skip.
///
/// The control holds a line for each model (`model = low, high`); a map is what
/// older graphs saved.
pub fn bands(value: Option<&Value>) -> Map<String, Value> {
    let mut kept: Map<String, Value> =
        super::toolbox::strings(value).iter().filter_map(|line| band(line)).collect();
    if let Some(rows) = value.and_then(Value::as_object) {
        for (model, row) in rows {
            if row.is_object() {
                kept.insert(model.clone(), row.clone());
            }
        }
    }
    kept
}

/// The judge fallback: a wired local model, and its bands id.
///
/// Python kept a handle whose `backend` is `gguf` — the local file it can score
/// with — which is a `Pool` route here, so the same rule is asked of the route.
pub fn judge(inputs: &PortValues) -> Option<(silk_models::ModelHandle, String)> {
    let handle = inputs.get("judge_model").and_then(model_wire::from_value)?;
    if !model_wire::is_local_pool(&handle) {
        return None;
    }
    let id = ensemble::judge_id(&handle);
    Some((handle, id))
}

/// One backend row of the spec.
fn backend(kind: &str, model: &str, egress: Option<bool>, url: &str, key_name: &str) -> Value {
    let mut entry = Map::new();
    entry.insert("kind".to_string(), json!(kind));
    entry.insert("model".to_string(), json!(model));
    if let Some(egress) = egress {
        entry.insert("egress".to_string(), json!(egress));
    }
    if !url.is_empty() {
        entry.insert("url".to_string(), json!(url));
    }
    if !key_name.is_empty() {
        entry.insert("key_name".to_string(), json!(key_name));
    }
    Value::Object(entry)
}

/// The node's own rows as the `silk_classifier`'s `spec`.
pub fn spec(
    inputs: &PortValues,
    judge_id: &str,
    decision: Option<&ensemble::Member>,
) -> Result<Value, NodeError> {
    let mode = {
        let read = controls::text_trimmed(inputs, "mode", DEFAULT_MODE)?;
        if MODES.contains(&read.as_str()) {
            read
        } else {
            DEFAULT_MODE.to_string()
        }
    };
    let egress_allowed = controls::flag(inputs, "egress_allowed", false)?;
    let tool_calls_per_run = controls::int(inputs, "tool_calls_per_run", DEFAULT_TOOL_CALLS)?.max(0);
    // A wired decision backend is the entry: pool-backed answers locally and
    // keyless, hosted carries its URL, its credential *name* and its egress.
    let decision_entry = match decision {
        Some(member) => {
            let map = member.handle.as_object().cloned().unwrap_or_default();
            let url = map.get("url").and_then(Value::as_str).unwrap_or("").trim_end_matches('/');
            let key_name = map.get("credential").and_then(Value::as_str).unwrap_or("");
            backend("systemone", &member.id, Some(!url.is_empty()), url, key_name)
        }
        None => backend("systemone", LOCAL_DECISION_MODEL, Some(false), "", ""),
    };
    Ok(json!({
        "mode": mode,
        "egress_allowed": egress_allowed,
        "tool_calls_per_run": tool_calls_per_run,
        "bands": Value::Object(bands(inputs.get("bands"))),
        "backends": [decision_entry, backend("local", judge_id, None, "", "")],
    }))
}

/// The `silk_classifier` handle one classifier describes.
pub fn handle(
    spec: &Value,
    decision: Option<&ensemble::Member>,
    judge: Option<&(silk_models::ModelHandle, String)>,
) -> Value {
    let mut chain: Vec<Value> = Vec::new();
    if let Some(member) = decision {
        chain.push(member.handle.clone());
    }
    if let Some((handle, _id)) = judge {
        chain.push(model_wire::to_value(handle));
    }
    json!({
        "chain": chain,
        "spec": spec,
        "bands": spec.get("bands").cloned().unwrap_or_else(|| json!({})),
        "meter": {"calls": 0, "failures": 0, "cost_usd": 0.0, "by_purpose": {}},
        "judge": judge.map(|(handle, _id)| model_wire::to_value(handle)).unwrap_or(Value::Null),
    })
}

/// The `stats` value: Python's dict, with the counters of a classifier that has
/// not been asked anything yet.
pub fn stats(spec: &Value) -> Value {
    let mut calibrated: Vec<&String> =
        spec.get("bands").and_then(Value::as_object).map(|bands| bands.keys().collect()).unwrap_or_default();
    calibrated.sort();
    let backends: Vec<&str> = spec
        .get("backends")
        .and_then(Value::as_array)
        .map(|entries| entries.iter().filter_map(|entry| entry["model"].as_str()).collect())
        .unwrap_or_default();
    json!({
        "mode": spec.get("mode").cloned().unwrap_or(json!(DEFAULT_MODE)),
        "backends": backends,
        "calibrated": calibrated,
        "calls": 0,
        "failures": 0,
        "cost_usd": 0.0,
        "by_purpose": {},
    })
}

/// The kernel.
#[derive(Debug, Default)]
pub struct ClassifierKernel;

impl SilkKernel for ClassifierKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, _cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let decision = ensemble::member("a", inputs.get("classifier_model"));
        let judge = judge(inputs);
        let judge_id =
            judge.as_ref().map(|(_handle, id)| id.clone()).unwrap_or_else(|| LOCAL_JUDGE_MODEL.to_string());
        // No status row: this node's one display is its wire, and §15.1 keeps a
        // kind's own choices off a control it does not declare.
        let spec = spec(inputs, &judge_id, decision.as_ref())?;
        Ok(Outputs::new()
            .with("classifier", handle(&spec, decision.as_ref(), judge.as_ref()))
            .with("stats", stats(&spec)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ports;
    use crate::sinks::RecordingSink;
    use serde_json::Value as Json;

    fn compute(inputs: PortValues) -> (Json, Json) {
        let mut sink = RecordingSink::new();
        let outputs = {
            let mut cx = SilkCx::detached("uid-classifier", &mut sink);
            ClassifierKernel.compute(&inputs, &mut cx).expect("a classifier describes itself")
        };
        (
            outputs.get("classifier").cloned().expect("classifier"),
            outputs.get("stats").cloned().expect("stats"),
        )
    }

    fn local_decision() -> Json {
        json!({
            "backend": "systemone", "role": "decision",
            "pool": "gguf:laya-3b", "model_path": "C:/models/laya-3b.gguf",
        })
    }

    fn hosted_decision() -> Json {
        json!({
            "backend": "systemone", "role": "decision", "model": "jev/jev-1.13.0",
            "url": "https://jev.example/v1/", "credential": "JEV_API_KEY", "egress": true,
        })
    }

    fn judge_handle() -> Json {
        model_wire::to_value(&model_wire::pool(
            "gguf:judge",
            Some(std::path::Path::new("C:/models/qwen3-8b.gguf")),
        ))
    }

    #[test]
    fn a_wired_decision_backend_is_the_entry_and_the_judge_follows_it() {
        let inputs = PortValues::new()
            .with("classifier_model", hosted_decision())
            .with("judge_model", judge_handle())
            .with("mode", "live")
            .with("egress_allowed", true)
            .with("tool_calls_per_run", 20)
            .with(
                "bands",
                json!({
                    "jev/jev-1.13.0": {"risk": 0.9},
                    "local/qwen3-8b": {"risk": 0.8},
                    "local/junk": "not a row",
                }),
            );
        let (classifier, stats) = compute(inputs);
        assert_eq!(classifier["spec"]["mode"], "live");
        assert_eq!(classifier["spec"]["egress_allowed"], true);
        assert_eq!(classifier["spec"]["tool_calls_per_run"], 20);
        assert_eq!(classifier["spec"]["backends"][0]["kind"], "systemone");
        assert_eq!(classifier["spec"]["backends"][0]["model"], "jev/jev-1.13.0");
        assert_eq!(classifier["spec"]["backends"][0]["url"], "https://jev.example/v1");
        assert_eq!(classifier["spec"]["backends"][0]["key_name"], "JEV_API_KEY");
        assert_eq!(classifier["spec"]["backends"][0]["egress"], true);
        assert_eq!(classifier["spec"]["backends"][1], json!({"kind": "local", "model": "local/qwen3-8b"}));
        assert_eq!(classifier["chain"].as_array().expect("a chain").len(), 2);
        assert_eq!(classifier["judge"]["route"]["model_path"], "C:/models/qwen3-8b.gguf");
        assert_eq!(classifier["bands"].as_object().expect("rows").len(), 2, "the junk row is skipped");
        ports::validate("silk_classifier", &classifier).expect("a silk_classifier");
        assert_eq!(stats["mode"], "live");
        assert_eq!(stats["backends"], json!(["jev/jev-1.13.0", "local/qwen3-8b"]));
        assert_eq!(stats["calibrated"], json!(["jev/jev-1.13.0", "local/qwen3-8b"]));
        assert_eq!(stats["calls"], 0);
        assert_eq!(stats["cost_usd"], 0.0);
    }

    #[test]
    fn a_pool_backed_decision_model_answers_locally_and_keyless() {
        let (classifier, _stats) = compute(PortValues::new().with("classifier_model", local_decision()));
        assert_eq!(classifier["spec"]["backends"][0]["model"], "local/laya-3b");
        assert_eq!(classifier["spec"]["backends"][0]["egress"], false);
        assert_eq!(classifier["spec"]["backends"][0].get("url"), None, "a pool has no URL");
        assert_eq!(classifier["chain"].as_array().expect("a chain").len(), 1);
    }

    #[test]
    fn with_nothing_wired_the_two_backends_are_the_local_defaults() {
        let (classifier, stats) = compute(PortValues::new());
        assert_eq!(
            classifier["spec"]["backends"],
            json!([
                {"kind": "systemone", "model": "local/decision", "egress": false},
                {"kind": "local", "model": "local/judge"},
            ])
        );
        assert_eq!(classifier["chain"], json!([]), "nothing wired is nothing asked");
        assert_eq!(classifier["judge"], Json::Null);
        assert_eq!(classifier["meter"]["calls"], 0);
        assert_eq!(stats["mode"], "shadow");
        assert_eq!(stats["calibrated"], json!([]));
        ports::validate("silk_classifier", &classifier).expect("a silk_classifier");
    }

    #[test]
    fn a_mode_or_a_budget_outside_its_row_falls_back_to_the_forms_own() {
        let (classifier, _stats) =
            compute(PortValues::new().with("mode", "telepathy").with("tool_calls_per_run", -5));
        assert_eq!(classifier["spec"]["mode"], "shadow");
        assert_eq!(classifier["spec"]["tool_calls_per_run"], 0, "the row's floor is 0");
    }

    #[test]
    fn a_chat_handle_on_the_decision_port_is_not_a_decision_backend() {
        // A `gguf` chat handle is not a `systemone` decision model: the entry stays
        // the local default and the chain is empty.
        let chat =
            model_wire::to_value(&model_wire::pool("gguf:qwen3", Some(std::path::Path::new("C:/m/q.gguf"))));
        let (classifier, _stats) = compute(PortValues::new().with("classifier_model", chat));
        assert_eq!(classifier["spec"]["backends"][0]["model"], LOCAL_DECISION_MODEL);
        assert_eq!(classifier["chain"], json!([]));
    }

    #[test]
    fn a_hosted_model_on_the_judge_port_is_no_judge() {
        let remote = model_wire::to_value(&model_wire::endpoint("openrouter", "https://x/v1", "m"));
        let (classifier, _stats) = compute(PortValues::new().with("judge_model", remote));
        assert_eq!(classifier["judge"], Json::Null);
        assert_eq!(classifier["spec"]["backends"][1]["model"], LOCAL_JUDGE_MODEL);
        // And neither is the shape Python wrote.
        let (classifier, _stats) =
            compute(PortValues::new().with("judge_model", json!({"backend": "gguf", "pool": "gguf:judge"})));
        assert_eq!(classifier["judge"], Json::Null);
    }

    #[test]
    fn the_bands_reader_keeps_only_rows() {
        let rows = bands(Some(&json!({"a": {"low": 0.1}, "b": [], "c": "x"})));
        assert_eq!(rows.len(), 1);
        assert_eq!(rows["a"]["low"], json!(0.1));
        assert!(bands(None).is_empty());
        assert!(bands(Some(&json!("nonsense"))).is_empty());
    }

    #[test]
    fn a_calibration_line_is_a_model_and_two_thresholds_in_order() {
        let lines = json!([
            "jev/1.13.0 = 0.2, 0.8",
            " local/a=b = 0,1 ",
            "no thresholds",
            "x = 0.8, 0.2",
            "y = 0.1",
            "z = 0, 2",
            "= 0, 1"
        ]);
        let rows = bands(Some(&lines));
        assert_eq!(rows.len(), 2, "{rows:?}");
        assert_eq!(rows["jev/1.13.0"], json!({"low": 0.2, "high": 0.8}));
        assert_eq!(rows["local/a=b"], json!({"low": 0.0, "high": 1.0}), "a model's name may hold a =");
    }

    #[test]
    fn a_port_of_the_wrong_shape_is_reported() {
        let mut sink = RecordingSink::new();
        let mut cx = SilkCx::detached("uid-classifier", &mut sink);
        let error =
            ClassifierKernel.compute(&PortValues::new().with("mode", json!({"a": 1})), &mut cx).unwrap_err();
        assert_eq!(error.message, "'mode' needs text, got a map");
    }

    #[test]
    fn the_declaration_is_the_one_the_registry_publishes() {
        let declaration = ClassifierKernel::declaration();
        assert_eq!(declaration["kind"], "silk.classifier");
        assert!(
            declaration["meta"].get("supersedes").is_none(),
            "SilkClassifierNode: a v7 declaration aliases no V6 class"
        );
        assert_eq!(declaration["state"]["api"], 6);
    }
}
