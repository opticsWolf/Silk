// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.worker` (§15.1 row 3): `SilkWorkerNode`, form **D** — a declaration and
//! a kernel, no renderer.
//!
//! The node **runs nothing**. It describes an agent — model, optional toolset,
//! optional role, a name and a speciality — and appends that description to the
//! chain arriving on `workers_in`, so a series of Worker nodes is one roster an
//! Orchestrator can delegate to. There is no other consumer of `silk_workers`:
//! wire the last one into the Orchestrator or the node does nothing at all.
//!
//! ## What travels
//!
//! Python carried a `WorkerSpec` dataclass; a wire here is JSON (§5), so the
//! spec's keys are its fields: `name`, `description`, `role`, `model`, and —
//! because Python carried them and dropping them would lose the worker's tools
//! and its caps — `toolset` and `usage_limits`. `model` is the key `silk_workers`
//! validates on (§5.3), so an Orchestrator can refuse a roster entry that has
//! nothing to generate with. Its home should be `silk-wire`, beside the other
//! descriptors; it lives here for now because this kind is its only producer
//! (§15.1 row 2, the Orchestrator, is the first consumer).
//!
//! ## The status line is the whole report
//!
//! Three things can make a worker unfit to delegate to, and none of them fails
//! the node (Python's rule, kept): no valid model, a budget that cannot be read,
//! a value that is not text. Each shows a status line saying the worker was not
//! added and returns the chain unchanged — a chain that grew with a worker
//! nobody can run would be delegated to, and would run uncapped (D26).
//!
//! ## Three differences from V6, all deliberate
//!
//! * **A `workers_in` that is not a list is refused**, with a message naming the
//!   fix. Python ran `list(value or [])` over whatever arrived, so a map came
//!   back as its own keys and a string as its characters — a chain of things that
//!   are not workers. The port's validator refuses such a value in any case, so
//!   this is the compute path the validator would otherwise hide.
//! * **The messages say "a map", not "dict"**, because they come from
//!   `PortValues::text`/`kind_of` — the wording every kind's readers use.
//! * **The default role is `silk_core::RoleSpec`'s shape** (`allow: null` is every
//!   tool) rather than Python's `Role` dict: that is the type the Orchestrator
//!   will hand its loop (§6.8), and it names itself `default` where Python had
//!   `id="default"`, `name="Default"`.

use serde_json::{json, Value};
use silk_core::Caps;

use crate::kernel::{kind_of, NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::ports::truthy;
use crate::registry::KindEntry;

use crate::migrate::worker as migrate;

use super::model_wire;
use super::parse_declaration;

/// The kind's declaration (`declarations/silk.worker.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.worker.json");

/// `silk.worker`'s registry entry.
pub const ENTRY: KindEntry = KindEntry {
    id: "silk.worker",
    declaration: DECLARATION,
    make: new_kernel,
    migrate: migrate_state,
    supersedes: &["SilkWorkerNode"],
    dropped_ports: &[],
    // `SilkAgentSpecNode` v1 → `SilkWorkerNode` v2 (D93) renamed both ends of
    // the chain. The widget names did not change, so this is the only half of
    // that rename a migration can express.
    renamed_ports: &[("agents_in", "workers_in"), ("agents", "workers")],
};

/// A new `silk.worker` kernel: what [`KindEntry::make`] hands a node.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(WorkerKernel)
}

/// §18's V6 migration for this kind, in `migrate::worker`.
pub fn migrate_state(from_version: u32, state: Value) -> Value {
    migrate::migrate_state(from_version, &state)
}

/// The unrestricted role a worker has when nothing is wired into `role`.
///
/// Python's `DEFAULT_ROLE` is `ALLOW_ALL` — every tool, no persona. Spelled as
/// the engine's `silk_core::RoleSpec` shape (`allow: null` is every tool, §6.8),
/// because that is the role the Orchestrator will hand its loop.
fn default_role() -> Value {
    json!({
        "name": "default",
        "instructions": "",
        "allow": Value::Null,
        "deny": [],
        "max_rounds": Value::Null,
    })
}

/// One worker, as the `silk_workers` wire carries it.
#[derive(Clone, Debug, PartialEq)]
pub struct WorkerSpec {
    /// What the orchestrator's model addresses it by.
    pub name: String,
    /// Its speciality, advertised through `list_workers`.
    pub description: String,
    /// A `silk_role` value.
    pub role: Value,
    /// A `model_handle` value.
    pub model: Value,
    /// A `silk_toolset` value; `None` is pure chat.
    pub toolset: Option<Value>,
    /// Its own caps, inside the orchestrator's shared budget (D26).
    pub usage_limits: Option<Caps>,
}

impl WorkerSpec {
    /// The JSON the chain carries.
    pub fn to_value(&self) -> Value {
        json!({
            "name": self.name,
            "description": self.description,
            "role": self.role,
            "model": self.model,
            "toolset": self.toolset,
            "usage_limits": self.usage_limits.as_ref().map(caps_value),
        })
    }

    /// The role's id, as Python's `getattr(role, "id", "?")` read it — `name`
    /// is a role's id on the wire (§5.1).
    fn role_id(&self) -> &str {
        self.role.get("name").and_then(Value::as_str).unwrap_or("?")
    }
}

/// The caps as the wire's keys: only the caps that were set.
fn caps_value(caps: &Caps) -> Value {
    let mut out = serde_json::Map::new();
    for (key, value) in [
        ("requests", caps.requests),
        ("tool_calls", caps.tool_calls),
        ("output_tokens", caps.output_tokens),
        ("input_tokens", caps.input_tokens),
    ] {
        if let Some(value) = value {
            out.insert(key.to_string(), json!(value));
        }
    }
    if let Some(cost) = caps.cost {
        out.insert("cost".to_string(), json!(cost));
    }
    Value::Object(out)
}

/// Whether a `model_handle` value can generate (Python's test, word for word).
///
/// Python truth-tested a `backend` and looked for something to run with; a
/// `ModelHandle` says the same thing through its route, so
/// [`model_wire::from_value`] is the test: it answers `Some` only for a
/// descriptor that names a pool, an endpoint or a chain of them. It is
/// deliberately not `ports::validate`: a handle whose route names nothing is
/// exactly the case the validator refuses and the node reports as "no valid
/// model connected", and the difference is a status line, not an error.
fn valid_model(model: &Value) -> bool {
    model_wire::from_value(model).is_some()
}

/// The kernel.
#[derive(Debug, Default)]
pub struct WorkerKernel;

impl SilkKernel for WorkerKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let chain = chain_of(inputs)?;
        let unchanged = |chain: &[Value]| Outputs::new().with("workers", json!(chain));

        let model = inputs.get("model_obj").cloned().unwrap_or(Value::Null);
        if !valid_model(&model) {
            cx.display("status", json!("No valid model connected — this worker is not added."));
            return Ok(unchanged(&chain));
        }

        let budget = match parse_budget(inputs.get("budget").cloned().unwrap_or(Value::Null)) {
            Ok(budget) => budget,
            Err(message) => {
                // Same answer as an invalid model: not added. A worker
                // registered without the caps someone typed would be delegated
                // to and would run uncapped (D26).
                cx.display("status", json!(format!("Budget not readable ({message}) - worker not added.")));
                return Ok(unchanged(&chain));
            }
        };

        let (name, description) = match (inputs.text("worker_name"), inputs.text("description")) {
            (Ok(name), Ok(description)) => (name, description),
            (Err(error), _) | (_, Err(error)) => {
                cx.display("status", json!(format!("Invalid input: {error} - worker not added.")));
                return Ok(unchanged(&chain));
            }
        };

        let toolset = inputs.get("toolset").filter(|value| !value.is_null()).cloned();
        let role = match inputs.get("role").filter(|value| is_present(value)) {
            Some(role) => role.clone(),
            None => default_role(),
        };
        let spec = WorkerSpec {
            name: if name.is_empty() { format!("worker{}", chain.len() + 1) } else { name },
            description,
            role,
            model,
            toolset,
            usage_limits: budget,
        };
        cx.display(
            "status",
            json!(format!(
                "Worker '{}' ready ({}, role '{}', {}). {} in chain.",
                spec.name,
                if spec.toolset.is_some() { "with toolset" } else { "chat-only" },
                spec.role_id(),
                describe_budget(spec.usage_limits.as_ref()),
                chain.len() + 1
            )),
        );
        let mut grown = chain;
        grown.push(spec.to_value());
        Ok(Outputs::new().with("workers", json!(grown)))
    }
}

/// Whether a wired value is something, rather than an unwired port: `null` and
/// an empty map are both "nothing arrived" (§5.3's absence rule).
fn is_present(value: &Value) -> bool {
    truthy(value)
}

/// The chain arriving on `workers_in`, which is a list of specs.
fn chain_of(inputs: &PortValues) -> Result<Vec<Value>, NodeError> {
    match inputs.get("workers_in") {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(items)) => Ok(items.clone()),
        Some(other) => Err(NodeError::new(format!(
            "'workers_in' needs a list of worker specs, got {}; chain Worker nodes into it",
            kind_of(other)
        ))),
    }
}

/// Python's `_BUDGET_KEYS`: what may be written left of the `=`, and the cap it
/// names. Nothing here is a prefix match — `req=5` is a typo, and a typo that
/// silently meant "no cap" is the failure this surface exists to prevent (D77).
const BUDGET_KEYS: [(&str, &str); 12] = [
    ("requests", "requests"),
    ("request", "requests"),
    ("turns", "requests"),
    ("tool_calls", "tool_calls"),
    ("tools", "tool_calls"),
    ("output_tokens", "output_tokens"),
    ("output", "output_tokens"),
    ("input_tokens", "input_tokens"),
    ("input", "input_tokens"),
    ("cost", "cost"),
    ("spend", "cost"),
    ("budget", "cost"),
];

/// `requests=20, output=8k` → caps. Blank is `None`: no cap at all.
///
/// Python's `parse_budget`, kept whole — including its refusal to be forgiving.
/// The caller asked for a ceiling, and a misspelled key that quietly parsed as
/// "unlimited" would be a budget that is not a budget (D77's shape). It also
/// refuses a value that is not text: the `budget` port takes pass-through wires,
/// and truth-testing a list raises, or its repr would be parsed as a budget.
pub fn parse_budget(value: Value) -> Result<Option<Caps>, String> {
    let body = match value {
        Value::Null => String::new(),
        Value::String(text) => text.trim().to_string(),
        other => return Err(format!("a budget is text, got {}", kind_of(&other))),
    };
    if body.is_empty() {
        return Ok(None);
    }

    let mut caps = Caps::default();
    let mut seen: Vec<(&'static str, f64)> = Vec::new();
    let normalised = body.replace(['\n', ';'], ",");
    for chunk in normalised.split(',') {
        let part = chunk.trim();
        if part.is_empty() {
            continue;
        }
        if !part.contains('=') && !part.contains(':') {
            return Err(format!(
                "'{part}' is not a limit. Write one per comma, as name=number -- for example \
                 'requests=20, output=8k'."
            ));
        }
        let unified = part.replace(':', "=");
        let (key, raw) = unified.split_once('=').unwrap_or((unified.as_str(), ""));
        let written = key.trim();
        let lowered = written.to_ascii_lowercase();
        let Some((_, field)) = BUDGET_KEYS.iter().find(|(name, _)| *name == lowered) else {
            let mut accepted: Vec<&str> = BUDGET_KEYS.iter().map(|(name, _)| *name).collect();
            accepted.sort_unstable();
            accepted.dedup();
            return Err(format!("'{written}' is not a limit name. Accepted: {}.", accepted.join(", ")));
        };
        let value =
            if *field == "cost" { parse_money(raw, &lowered)? } else { parse_number(raw, &lowered)? as f64 };
        if let Some((_, before)) = seen.iter().find(|(name, _)| name == field) {
            if *before != value {
                return Err(format!("'{written}' sets {field} twice, to {before} and {value}."));
            }
        }
        seen.push((field, value));
        match *field {
            "requests" => caps.requests = Some(value as u64),
            "tool_calls" => caps.tool_calls = Some(value as u64),
            "output_tokens" => caps.output_tokens = Some(value as u64),
            "input_tokens" => caps.input_tokens = Some(value as u64),
            _ => caps.cost = Some(value),
        }
    }
    Ok(Some(caps))
}

/// `8k` → 8000. Rejects zero, negatives and anything unreadable.
fn parse_number(raw: &str, key: &str) -> Result<u64, String> {
    let text = raw.trim().to_ascii_lowercase().replace(['_', ','], "");
    let (scale, digits) = if let Some(head) = text.strip_suffix('k') {
        (1_000_u64, head)
    } else if let Some(head) = text.strip_suffix('m') {
        (1_000_000, head)
    } else {
        (1, text.as_str())
    };
    let count: i64 = digits.parse().map_err(|_| format!("{key}: '{}' is not a number", raw.trim()))?;
    let value = count.saturating_mul(scale as i64);
    if value <= 0 {
        return Err(format!(
            "{key}: {value} is not a budget. Leave the field empty for no cap; a cap of zero would \
             refuse the run's first request."
        ));
    }
    Ok(value as u64)
}

/// `$0.50` / `0.50` / `50c` → 0.5. Rejects zero and negatives.
fn parse_money(raw: &str, key: &str) -> Result<f64, String> {
    let text = raw.trim().to_ascii_lowercase().replace(['_', ','], "");
    let text = text.trim_start_matches('$').replace("usd", "");
    let text = text.trim();
    // Python's `endswith("c") and not endswith("usdc")` cannot tell the two
    // apart once "usd" has gone, so a trailing `c` is always cents.
    let (scale, text) = match text.strip_suffix('c') {
        Some(head) => (0.01, head),
        None => (1.0, text),
    };
    let amount: f64 = text.parse().map_err(|_| format!("{key}: '{}' is not an amount", raw.trim()))?;
    let value = amount * scale;
    if value <= 0.0 {
        return Err(format!(
            "{key}: {value} is not a budget. Leave the field empty for no cap; a cap of zero would \
             refuse the run's first request."
        ));
    }
    Ok(value)
}

/// `requests 20, output 8,000` — the status line's half (Python's
/// `describe_budget`), in Python's field order.
pub fn describe_budget(caps: Option<&Caps>) -> String {
    let Some(caps) = caps else {
        return "no budget".to_string();
    };
    let mut parts: Vec<String> = Vec::new();
    for (label, value) in [
        ("requests", caps.requests),
        ("tool calls", caps.tool_calls),
        ("output", caps.output_tokens),
        ("input", caps.input_tokens),
    ] {
        if let Some(value) = value.filter(|value| *value > 0) {
            parts.push(format!("{label} {}", commas(value)));
        }
    }
    if let Some(cost) = caps.cost.filter(|cost| *cost != 0.0) {
        parts.push(format!("cost {}", silk_core::limits::format_cost(cost)));
    }
    if parts.is_empty() {
        "no budget".to_string()
    } else {
        parts.join(", ")
    }
}

/// `20000` → `20,000` (Python's `{:,}`).
fn commas(value: u64) -> String {
    let digits = value.to_string();
    let mut grouped = String::new();
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            grouped.push(',');
        }
        grouped.push(digit);
    }
    grouped
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sinks::RecordingSink;

    fn compute(inputs: PortValues) -> (Value, String) {
        let mut sink = RecordingSink::new();
        let workers = {
            let mut cx = SilkCx::detached("uid-worker", &mut sink);
            WorkerKernel
                .compute(&inputs, &mut cx)
                .expect("a worker with text inputs does not fail")
                .get("workers")
                .cloned()
                .unwrap_or(Value::Null)
        };
        let status = sink.last_display("status").and_then(Value::as_str).unwrap_or("").to_string();
        (workers, status)
    }

    /// A local model, as the GGUF Loader writes one.
    fn model() -> Value {
        model_wire::to_value(&model_wire::pool(
            "gguf:qwen3-8b",
            Some(std::path::Path::new("C:/models/qwen3-8b.gguf")),
        ))
    }

    #[test]
    fn a_worker_with_a_model_and_a_budget_joins_the_chain() {
        let inputs = PortValues::new()
            .with("model_obj", model())
            .with("worker_name", "researcher")
            .with("description", " researches the web ")
            .with("budget", "requests=20, output=8k");
        let (workers, status) = compute(inputs);
        assert_eq!(
            workers,
            json!([{
                "name": "researcher",
                "description": "researches the web",
                "role": default_role(),
                "model": model(),
                "toolset": Value::Null,
                "usage_limits": {"requests": 20, "output_tokens": 8000},
            }])
        );
        assert_eq!(
            status,
            "Worker 'researcher' ready (chat-only, role 'default', requests 20, output 8,000). 1 in \
             chain."
        );
    }

    #[test]
    fn the_chain_arriving_on_the_port_is_kept_in_order() {
        let inputs = PortValues::new()
            .with("model_obj", model())
            .with("workers_in", json!([{"name": "first", "model": model()}]))
            .with("toolset", json!({"recipe": {}}));
        let (workers, status) = compute(inputs);
        let specs = workers.as_array().unwrap();
        assert_eq!(specs.len(), 2);
        assert_eq!(specs[0]["name"], "first");
        assert_eq!(specs[1]["name"], "worker2", "unnamed workers are numbered by the chain");
        assert!(status.contains("(with toolset, role 'default', no budget). 2 in chain."), "{status}");
    }

    #[test]
    fn no_model_means_no_worker_and_pythons_status_line() {
        let inputs = PortValues::new().with("worker_name", "x");
        let (workers, status) = compute(inputs);
        assert_eq!(workers, json!([]));
        assert_eq!(status, "No valid model connected — this worker is not added.");
    }

    #[test]
    fn a_handle_without_a_route_is_no_model_either() {
        // The shape Python wrote is not a handle any more: nothing names a route.
        let inputs = PortValues::new().with("model_obj", json!({"backend": "gguf", "model": "x"}));
        let (workers, status) = compute(inputs);
        assert_eq!(workers, json!([]));
        assert!(status.starts_with("No valid model connected"), "{status}");
    }

    #[test]
    fn an_unreadable_budget_keeps_the_chain_and_says_which_part_failed() {
        let inputs = PortValues::new().with("model_obj", model()).with("budget", "req=5");
        let (workers, status) = compute(inputs);
        assert_eq!(workers, json!([]));
        assert_eq!(
            status,
            "Budget not readable ('req' is not a limit name. Accepted: budget, cost, input, \
             input_tokens, output, output_tokens, request, requests, spend, tool_calls, tools, \
             turns.) - worker not added."
        );
    }

    #[test]
    fn a_budget_port_that_is_not_text_is_reported_rather_than_parsed() {
        let inputs = PortValues::new().with("model_obj", model()).with("budget", json!(["a"]));
        let (workers, status) = compute(inputs);
        assert_eq!(workers, json!([]));
        assert_eq!(status, "Budget not readable (a budget is text, got a list) - worker not added.");
    }

    #[test]
    fn a_value_that_is_not_text_is_a_status_line_not_a_failure() {
        let inputs = PortValues::new().with("model_obj", model()).with("worker_name", json!({"a": 1}));
        let (workers, status) = compute(inputs);
        assert_eq!(workers, json!([]));
        assert_eq!(status, "Invalid input: 'worker_name' needs text, got a map - worker not added.");
    }

    #[test]
    fn a_wired_role_is_carried_and_its_name_is_the_id_the_status_shows() {
        let inputs = PortValues::new()
            .with("model_obj", model())
            .with("role", json!({"name": "planner", "instructions": "plan"}));
        let (workers, status) = compute(inputs);
        assert_eq!(workers[0]["role"]["name"], "planner");
        assert!(status.contains("role 'planner'"), "{status}");
    }

    #[test]
    fn an_empty_role_map_is_no_role_at_all() {
        let inputs = PortValues::new().with("model_obj", model()).with("role", json!({}));
        let (workers, _status) = compute(inputs);
        assert_eq!(workers[0]["role"], default_role());
    }

    #[test]
    fn a_workers_port_that_is_not_a_list_is_refused() {
        let mut sink = RecordingSink::new();
        let mut cx = SilkCx::detached("uid-worker", &mut sink);
        let error = WorkerKernel
            .compute(&PortValues::new().with("workers_in", json!({"a": 1})), &mut cx)
            .unwrap_err();
        assert_eq!(
            error.message,
            "'workers_in' needs a list of worker specs, got a map; chain Worker \
             nodes into it"
        );
    }

    #[test]
    fn the_budget_grammar_is_pythons() {
        // k / m suffixes, underscores and commas, and the long names.
        let caps = parse_budget(json!("requests=5, tool_calls=1_0, output=2k, input=1m")).unwrap();
        assert_eq!(
            caps,
            Some(Caps {
                requests: Some(5),
                tool_calls: Some(10),
                output_tokens: Some(2_000),
                input_tokens: Some(1_000_000),
                cost: None,
            })
        );
        // A colon is an equals, and a semicolon or newline is a comma.
        assert_eq!(parse_budget(json!("turns:3; output:8k")).unwrap().unwrap().requests, Some(3));
        // Money, in the three spellings the field documents.
        for text in ["cost=$0.50", "cost=0.50", "cost=50c"] {
            assert_eq!(parse_budget(json!(text)).unwrap().unwrap().cost, Some(0.5), "{text}");
        }
    }

    #[test]
    fn a_blank_budget_is_no_cap_and_zero_is_not_a_cap() {
        assert_eq!(parse_budget(Value::Null).unwrap(), None);
        assert_eq!(parse_budget(json!("  ")).unwrap(), None);
        let zero = parse_budget(json!("requests=0")).unwrap_err();
        assert!(zero.contains("requests: 0 is not a budget"), "{zero}");
        let cents = parse_budget(json!("cost=0c")).unwrap_err();
        assert!(cents.contains("cost: 0 is not a budget"), "{cents}");
    }

    #[test]
    fn the_errors_name_the_part_that_could_not_be_read() {
        assert_eq!(
            parse_budget(json!("requests")).unwrap_err(),
            "'requests' is not a limit. Write one per comma, as name=number -- for example \
             'requests=20, output=8k'."
        );
        assert_eq!(parse_budget(json!("requests=lots")).unwrap_err(), "requests: 'lots' is not a number");
        assert_eq!(parse_budget(json!("cost=lots")).unwrap_err(), "cost: 'lots' is not an amount");
        assert_eq!(
            parse_budget(json!("requests=5, turns=6")).unwrap_err(),
            "'turns' sets requests twice, to 5 and 6."
        );
        // The same cap written twice with the same value is not an error.
        assert_eq!(parse_budget(json!("requests=5, turns=5")).unwrap().unwrap().requests, Some(5));
    }

    #[test]
    fn the_status_half_of_a_budget_reads_like_pythons() {
        assert_eq!(describe_budget(None), "no budget");
        assert_eq!(describe_budget(Some(&Caps::default())), "no budget");
        let caps = Caps {
            requests: Some(20),
            tool_calls: Some(1_500),
            output_tokens: Some(8_000),
            input_tokens: None,
            cost: Some(0.5),
        };
        assert_eq!(
            describe_budget(Some(&caps)),
            "requests 20, tool calls 1,500, output 8,000, cost \
             $0.50"
        );
    }

    #[test]
    fn the_declaration_is_the_one_the_registry_publishes() {
        let declaration = WorkerKernel::declaration();
        assert_eq!(declaration["kind"], "silk.worker");
        assert_eq!(declaration["meta"]["supersedes"][0], "SilkWorkerNode");
        assert_eq!(declaration["meta"]["version"], 2, "V6's node_version");
    }
}
