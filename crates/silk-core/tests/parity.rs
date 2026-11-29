// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Recorded-transcript parity with Python Silk (SILK_RUST_PLAN §19.3).
//!
//! `parity/record.py` ran every scenario of `parity/scenarios.json` through
//! Python's `AgentLoop` and wrote the streams to `parity/recorded.json`.
//! Here the same spec drives the Rust loop, and the two streams must match
//! after normalising what is allowed to differ:
//!
//! * ids and timings (`call_id`, `ts`, `tps`, `elapsed_s`), `model`, and
//!   the cap figures on `usage_limit`, which Python leaves at 0;
//! * the events only Rust emits: `model.request`, `model.response`,
//!   `run.finished`, `tool.denied`, `prefix.changed`, `cost.update`;
//! * fields only Rust carries (Python's keys are compared, Rust's extras
//!   are not);
//! * `run.result` after a model error: Rust always says how a run ended
//!   (G13), Python ends a failed run with the error alone.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use serde_json::{json, Map, Value as J};
use silk_core::calling::fence;
use silk_core::fake::{FakeEngine, FakeTools, Reply};
use silk_core::{
    AgentLoop, Caps, Mode, ReflectionConfig, RetryPolicy, RunControl, RunEvent, RunInput, UsageLimits,
    DEFAULT_MAX_ROUNDS,
};

const RUST_ONLY: [&str; 6] =
    ["model.request", "model.response", "run.finished", "tool.denied", "prefix.changed", "cost.update"];
/// `limit_value`/`current_value`: Python's loop never fills them (they stay
/// at the dataclass default 0); Rust reports the cap and the usage.
const IGNORED: [&str; 8] =
    ["call_id", "ts", "tps", "elapsed_s", "model", "timestamp", "limit_value", "current_value"];

fn dir() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("parity")
}

fn load(name: &str) -> J {
    let text = std::fs::read_to_string(dir().join(name)).expect(name);
    serde_json::from_str(&text).expect(name)
}

fn reply(r: &J) -> Reply {
    if let Some(f) = r.get("fail").and_then(J::as_str) {
        return Reply::Fail(f.into());
    }
    let mut parts: Vec<String> = Vec::new();
    if let Some(t) = r.get("text").and_then(J::as_str).filter(|t| !t.is_empty()) {
        parts.push(t.into());
    }
    for c in r.get("calls").and_then(J::as_array).into_iter().flatten() {
        parts.push(fence(c[0].as_str().unwrap(), c[1].clone()));
    }
    Reply::Text(parts.join("\n"))
}

async fn run_rust(spec: &J) -> Vec<J> {
    let mut engine = FakeEngine::new(spec["replies"].as_array().unwrap().iter().map(reply));
    engine.prompt_tokens = Some(spec.get("prompt_tokens").and_then(J::as_u64).unwrap_or(1));
    engine.system = spec.get("system_prompt").and_then(J::as_str).map(str::to_string);

    let caps = spec.get("caps").cloned().unwrap_or(json!({}));
    let cap = |k: &str| caps.get(k).and_then(J::as_u64);
    let limits = UsageLimits::new(Caps {
        requests: cap("requests"),
        tool_calls: cap("tool_calls"),
        input_tokens: cap("input_tokens"),
        output_tokens: cap("output_tokens"),
        cost: caps.get("cost").and_then(J::as_f64),
    });
    let reflection = ReflectionConfig {
        max_retries: spec.get("max_retries").and_then(J::as_u64).unwrap_or(2) as u32,
        ..ReflectionConfig::default()
    };
    let retry = RetryPolicy {
        retries: spec.get("transient_retries").and_then(J::as_u64).unwrap_or(3) as u32,
        base: Duration::from_millis(1),
        jitter: 0.0,
    };
    let control = RunControl::new("parity");
    for p in spec.get("post").and_then(J::as_array).into_iter().flatten() {
        let mode = match p[1].as_str().unwrap() {
            "steer" => Mode::Steer,
            "interrupt" => Mode::Interrupt,
            _ => Mode::Queue,
        };
        control.post(p[0].as_str().unwrap(), mode);
    }
    match spec.get("stop").and_then(J::as_str) {
        Some("soft") => control.request_stop(false),
        Some("force") => control.request_stop(true),
        _ => {}
    }

    let mut lp = AgentLoop::new(engine.boxed())
        .limits(Arc::new(limits))
        .reflection(reflection)
        .retry(retry)
        .control(control)
        .max_rounds(spec.get("max_rounds").and_then(J::as_u64).map_or(DEFAULT_MAX_ROUNDS, |n| n as u32));
    if let Some(tools) = spec.get("tools").and_then(J::as_object) {
        lp = lp.tools(Arc::new(FakeTools::new(
            tools.iter().map(|(k, v)| (k.clone(), v.as_str().unwrap().to_string())),
        )));
    }
    let mut gen = Map::new();
    gen.insert("max_tokens".into(), json!(32));
    let mut events: Vec<RunEvent> = Vec::new();
    lp.run(RunInput { text: Some("do the thing".into()), gen }, &mut events).await;
    events
        .iter()
        .map(|e| {
            let mut body = e.event.body();
            body.insert("type".into(), J::String(e.kind().into()));
            J::Object(body)
        })
        .collect()
}

fn scrub(v: &J) -> J {
    match v {
        J::Object(m) => J::Object(
            m.iter()
                .filter(|(k, _)| !IGNORED.contains(&k.as_str()))
                .map(|(k, v)| (k.clone(), scrub(v)))
                .collect(),
        ),
        J::Array(a) => J::Array(a.iter().map(scrub).collect()),
        // 1 and 1.0 are the same number to both sides.
        J::Number(n) => n.as_f64().map_or(v.clone(), |f| json!(f)),
        _ => v.clone(),
    }
}

/// Python's keys only: a field Rust adds is not a difference.
fn project(py: &J, rs: &J) -> J {
    match (py, rs) {
        (J::Object(p), J::Object(r)) => J::Object(
            p.keys()
                .map(|k| (k.clone(), r.get(k).map_or(J::String("<missing>".into()), |rv| project(&p[k], rv))))
                .collect(),
        ),
        (J::Array(p), J::Array(r)) if p.len() == r.len() => {
            J::Array(p.iter().zip(r).map(|(a, b)| project(a, b)).collect())
        }
        _ => rs.clone(),
    }
}

fn compare(name: &str, py: &[J], rs: &[J]) -> Result<(), String> {
    let py: Vec<J> = py.iter().map(scrub).collect();
    let mut rs: Vec<J> =
        rs.iter().filter(|e| !RUST_ONLY.contains(&e["type"].as_str().unwrap_or(""))).map(scrub).collect();
    let has_result = |v: &[J]| v.iter().any(|e| e["type"] == "run.result");
    if !has_result(&py) && py.last().is_some_and(|e| e["type"] == "error") {
        rs.retain(|e| e["type"] != "run.result");
    }
    let types = |v: &[J]| v.iter().map(|e| e["type"].as_str().unwrap_or("").to_string()).collect::<Vec<_>>();
    if types(&py) != types(&rs) {
        return Err(format!(
            "{name}: event order differs\n  python: {:?}\n  rust:   {:?}",
            types(&py),
            types(&rs)
        ));
    }
    for (i, (p, r)) in py.iter().zip(&rs).enumerate() {
        let r = project(p, r);
        if *p != r {
            return Err(format!(
                "{name}: event {i} ({}) differs\n  python: {}\n  rust:   {}",
                p["type"],
                serde_json::to_string(p).unwrap(),
                serde_json::to_string(&r).unwrap()
            ));
        }
    }
    Ok(())
}

#[tokio::test]
async fn recorded_python_streams_match() {
    let spec = load("scenarios.json");
    let recorded = load("recorded.json");
    let mut failures: BTreeMap<String, String> = BTreeMap::new();
    let mut matched = 0;
    let scenarios = spec["scenarios"].as_array().unwrap();
    for s in scenarios {
        let name = s["name"].as_str().unwrap();
        let py = recorded[name].as_array().unwrap_or_else(|| panic!("{name} not recorded: run record.py"));
        let rs = run_rust(s).await;
        match compare(name, py, &rs) {
            Ok(()) => matched += 1,
            Err(e) => {
                failures.insert(name.into(), e);
            }
        }
    }
    let report: Vec<_> = failures.values().cloned().collect();
    assert!(failures.is_empty(), "{matched}/{} scenarios match\n{}", scenarios.len(), report.join("\n\n"));
    assert!(matched >= 20, "the M-S1 gate is 20 scenarios, {matched} match");
}
