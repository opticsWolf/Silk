// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.map` (§20, M-S10): form **D** — a declaration and a kernel.
//!
//! One prompt, many items, one answer each — and a bound on how many may be in
//! flight. It is the fan-out §20 asks for: a folder of documents, a list of
//! claims, a column of a table, all asked the same question.
//!
//! ## Order in, order out
//!
//! The answers arrive in whatever order the model finishes them, so they are
//! written into a slot per index and handed out in the order the items went in.
//! A caller that wires `results` into a table next to the list it fed in
//! therefore reads row *i* of both, which is the whole contract of a `map`.
//!
//! ## A bound, and one home for it
//!
//! `max_concurrency` (4 unless a person says otherwise) is a
//! [`Semaphore`](tokio::sync::Semaphore) every item must hold a permit from for
//! its *whole* request — not just its start — so a pool with two slots is not
//! handed twenty simultaneous prompts because the kernel looked eager. It is
//! the same reason the permits are held across the model call and not released
//! between rounds: the cost of a request is the request.
//!
//! ## One failed item is not a failed map
//!
//! A model that refuses one item must not lose the other nineteen answers, so
//! `errors` collects `{index, message}` and that slot of `results` stays `null`.
//! Both lists are the same length as the items, which is what makes them
//! zipper-able.
//!
//! ## Rendering is `{item}` and `{index}` and nothing else
//!
//! No template engine, no partials: two substitutions, so the prompt a person
//! saved is the prompt the model reads. An item that is not text is its JSON
//! spelling, because a list of `{path, text}` maps is exactly the shape this
//! node is wired with.

use std::sync::Arc;
use std::time::Duration;

use serde_json::{json, Value};
use silk_core::RoleSpec;
use tokio::sync::Semaphore;
use tokio::task::JoinSet;

use crate::kernel::{detached_error, NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::registry::KindEntry;

use super::controls;
use super::model_wire;
use super::parse_declaration;
use super::sub_agent::{resolve_engine, respond, EngineFactory};

/// The kind's declaration (`declarations/silk.map.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.map.json");

/// The list to fan out over.
pub const ITEMS_PORT: &str = "items";
/// The model every item is answered with.
pub const MODEL_PORT: &str = "model_obj";

/// One answer per item, in input order.
pub const RESULTS_PORT: &str = "results";
/// What went wrong, per item.
pub const ERRORS_PORT: &str = "errors";

/// The prompt each item is asked.
pub const TEMPLATE_CONTROL: &str = "prompt_template";
/// How many items may be in flight at once.
pub const CONCURRENCY_CONTROL: &str = "max_concurrency";
/// Standing instructions.
pub const SYSTEM_CONTROL: &str = "system_prompt";
/// The one-line status display.
pub const STATUS_CONTROL: &str = "status";

/// What an item is asked when a person has not written a template.
pub const DEFAULT_TEMPLATE: &str = "Answer this in one line:\n{item}";

/// How many items are in flight when nothing says otherwise.
pub const DEFAULT_CONCURRENCY: i64 = 4;

/// The ceiling the control's own maximum declares.
pub const MAX_CONCURRENCY: i64 = 64;

/// What the wait names when it has to say what did not answer.
pub const FANNING_OUT: &str = "a map's model";

/// How long the whole fan-out may take: every item, in waves of
/// `max_concurrency`, so it is a run rather than a request.
pub const MAP_TIMEOUT: Duration = Duration::from_secs(1800);

/// `silk.map`'s registry entry.
pub const ENTRY: KindEntry = KindEntry { id: "silk.map", declaration: DECLARATION, make: new_kernel };

/// A new `silk.map` kernel: what [`KindEntry::make`] hands a node.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(MapKernel::default())
}

/// The `silk.map` kernel.
#[derive(Default)]
pub struct MapKernel {
    /// `None` in production: the runtime's model registry answers (§5).
    engines: Option<EngineFactory>,
}

impl MapKernel {
    /// A kernel with no engine factory: the runtime's models.
    pub fn new() -> Self {
        Self::default()
    }

    /// This kernel, generating through *factory* instead of the runtime.
    #[must_use]
    pub fn with_engine_factory(mut self, factory: EngineFactory) -> Self {
        self.engines = Some(factory);
        self
    }
}

impl SilkKernel for MapKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let items = items_of(inputs)?;
        if items.is_empty() {
            cx.display(STATUS_CONTROL, json!("Nothing to fan out: wire a list into `items`."));
            return Ok(Outputs::new().with(RESULTS_PORT, json!([])).with(ERRORS_PORT, json!([])));
        }
        let Some(handle) = inputs.get(MODEL_PORT).and_then(model_wire::from_value) else {
            cx.display(STATUS_CONTROL, json!("No model: wire one into `model_obj`."));
            return Err(NodeError::new("'model_obj' names no model to answer the items with"));
        };
        let template = controls::text(inputs, TEMPLATE_CONTROL, DEFAULT_TEMPLATE)?;
        let system = controls::text(inputs, SYSTEM_CONTROL, "")?;
        let limit = controls::int(inputs, CONCURRENCY_CONTROL, DEFAULT_CONCURRENCY)?.clamp(1, MAX_CONCURRENCY)
            as usize;
        let prompts: Vec<String> =
            items.iter().enumerate().map(|(index, item)| render(&template, item, index)).collect();
        let total = prompts.len();

        let runtime = cx.runtime_arc().ok_or_else(|| detached_error(FANNING_OUT))?.clone();
        let factory = self.engines.clone();
        let node = cx.node_uid().to_string();
        let fanned = cx.wait(FANNING_OUT, MAP_TIMEOUT, async move {
            let permits = Arc::new(Semaphore::new(limit));
            let mut tasks = JoinSet::new();
            for (index, prompt) in prompts.into_iter().enumerate() {
                let permits = Arc::clone(&permits);
                let factory = factory.clone();
                let handle = handle.clone();
                let runtime = Arc::clone(&runtime);
                let system = system.clone();
                // The session is the item's place in this node's fan-out, not a
                // fresh id: D47 keys model affinity by the session, so item 3 of
                // this node keeps landing on the same pool member across runs.
                let session = format!("{node}#{index}");
                tasks.spawn(async move {
                    // The permit is held for the whole request: a bound on how
                    // many prompts a pool is handed at once, not on how many
                    // futures exist.
                    let _permit = permits.acquire().await;
                    let answered = async {
                        let engine =
                            resolve_engine(factory, runtime, handle, session, system).await?;
                        respond(engine, prompt, RoleSpec::default(), 1).await.map(|(text, _)| text)
                    }
                    .await;
                    (index, answered)
                });
            }
            let mut results: Vec<Value> = vec![Value::Null; total];
            let mut errors: Vec<Value> = Vec::new();
            while let Some(joined) = tasks.join_next().await {
                match joined {
                    Ok((index, Ok(text))) => results[index] = json!(text),
                    Ok((index, Err(message))) => {
                        errors.push(json!({"index": index, "message": message}));
                    }
                    Err(error) => {
                        errors.push(json!({"index": Value::Null, "message": format!("an item's task failed: {error}")}));
                    }
                }
            }
            // Join order is completion order; the error list is reported in the
            // order the items were listed, like `results`.
            errors.sort_by_key(|error| error["index"].as_u64().unwrap_or(u64::MAX));
            (results, errors)
        })?;
        let (results, errors) = fanned;

        let answered = results.iter().filter(|value| !value.is_null()).count();
        cx.display(STATUS_CONTROL, json!(status_line(total, answered, errors.len())));
        Ok(Outputs::new().with(RESULTS_PORT, Value::Array(results)).with(ERRORS_PORT, Value::Array(errors)))
    }
}

/// The list `items` carries: `[]` when nothing is wired, an error when the wire
/// carries something that is not a list.
fn items_of(inputs: &PortValues) -> Result<Vec<Value>, NodeError> {
    match inputs.get(ITEMS_PORT) {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(items)) => Ok(items.clone()),
        Some(other) => Err(NodeError::new(format!("'items' needs a list, got {}", kind_of(other)))),
    }
}

/// The prompt one item is asked: `{item}` is its JSON spelling (text as it is)
/// and `{index}` is its position in the list.
pub fn render(template: &str, item: &Value, index: usize) -> String {
    let text = match item {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    };
    template.replace("{item}", &text).replace("{index}", &index.to_string())
}

/// The one-line status: how many items, how many answered, how many did not.
pub fn status_line(total: usize, answered: usize, failed: usize) -> String {
    if failed == 0 {
        format!("{total} items · {answered} answered")
    } else {
        format!("{total} items · {answered} answered · {failed} failed")
    }
}

/// The JSON kind of *value*, for an error message ("got a map").
fn kind_of(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(number) if number.is_f64() => "a number",
        Value::Number(_) => "an integer",
        Value::String(_) => "text",
        Value::Array(_) => "a list",
        Value::Object(_) => "a map",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_template_is_rendered_with_the_item_and_its_index() {
        assert_eq!(render("{index}: {item}!", &json!("a"), 0), "0: a!");
        assert_eq!(render("{item}", &json!({"path": "a.txt"}), 7), r#"{"path":"a.txt"}"#);
        assert_eq!(render("no placeholders", &json!(1), 0), "no placeholders");
        // A template with braces that are not placeholders is left alone.
        assert_eq!(render("{\"a\": 1} {item}", &json!("x"), 0), "{\"a\": 1} x");
    }

    #[test]
    fn the_status_line_counts_what_happened() {
        assert_eq!(status_line(3, 3, 0), "3 items · 3 answered");
        assert_eq!(status_line(3, 2, 1), "3 items · 2 answered · 1 failed");
    }

    #[test]
    fn a_wire_that_is_not_a_list_names_the_port() {
        let inputs = PortValues::new().with(ITEMS_PORT, json!({"a": 1}));
        assert_eq!(items_of(&inputs).unwrap_err().message, "'items' needs a list, got a map");
        assert!(items_of(&PortValues::new()).unwrap().is_empty());
    }
}
