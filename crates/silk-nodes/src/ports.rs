// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The port validators (SILK_RUST_PLAN §5.3): one rule per port type.
//!
//! Weave calls [`validate`] at connect time and before an evaluation, so a
//! malformed value is refused *at the port* rather than discovered two nodes
//! later by a sandbox behaving oddly (Python's D17). The rules are Python
//! Silk's, from `nodes/silk_ports.py`, and the one rule they all share is its
//! first sentence: **absence passes** — an empty map, an unwired input, `None` —
//! and only a *populated* value is held to its shape. A failure message names
//! the fix: which key is missing, and which node makes the value that has it.
//!
//! ## What changed in the port: an attribute became a key
//!
//! Python's ports were duck-typed objects, so several rules asked `hasattr`.
//! A wire here is a JSON map (§5), so the same question is asked of the map's
//! keys. The mapping, and nothing else, is the difference between the two:
//!
//! | port | Python asked for | this asks for |
//! |---|---|---|
//! | `silk_toolbox` | `execute_tool_calls_async` | `"recipe"`, the recipe the box is rebuilt from |
//! | `silk_toolset` | `execute_tool_calls_async` | `"recipe"` |
//! | `silk_role` | `selector` and `id` | `"toolset"` and `"name"` |
//! | `mcp_servers` | `enabled_sessions` | `"servers"` |
//! | `silk_plan` | `is_explicit`, or a dict | a map (any) |
//! | `silk_classifier` | `for_run` and `spec` | `"chain"` and `"spec"` |
//! | `okf_graph` | `call` and `spec` | `"db_path"` |
//! | `silk_workers` | `model_handle` | `"model"` |
//! | `toolchains` | `executable` | `"executable"` |
//!
//! `events`, `gen_params` and `pool_info` were plain `dict` wires in Python — no
//! custom type, no rule beyond "a map" — so that is the whole of their rule
//! here too; `silk-wire` merely gives them a name and a colour.
//!
//! ## Two model wires, not one
//!
//! `model_handle` is a **chat** model, so its rule is `silk-models`'
//! [`ModelHandle`] itself: a populated value must deserialize as one *and* name
//! something a run can generate with. `embedder_model` is the other half of the
//! split (§5.3): an embedding model, which both loaders describe with a
//! `backend`, `role: "embedding"` and the `pool` lease a sidecar is asked for,
//! and which the Knowledge Graph reads exactly those three keys from. One port
//! each is what lets the canvas refuse a chat model on an embedder port instead
//! of a node discovering it two steps later.

use serde_json::{Map, Value};
use silk_models::ModelHandle;

use crate::kernel::kind_of;

/// A port refused a value: which port, and what to do about it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PortError {
    /// The port type's name, as `silk-wire` spells it.
    pub port: String,
    /// The fix, in one sentence: `needs "backend"; wire a Model node`.
    pub message: String,
}

impl PortError {
    /// *port* refused *message*.
    pub fn new(port: impl Into<String>, message: impl Into<String>) -> Self {
        Self { port: port.into(), message: message.into() }
    }

    /// A name no Silk port type has.
    pub fn unknown(port: &str) -> Self {
        Self::new(
            port,
            format!(
                "is not a Silk port type; silk-wire registers {} of them",
                silk_wire::ports::PORT_TYPES.len()
            ),
        )
    }
}

impl std::fmt::Display for PortError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.port, self.message)
    }
}

impl std::error::Error for PortError {}

/// Whether a populated value is what *port_type* carries.
///
/// * `value` — the wire's value: `Null` when nothing is wired, which passes for
///   every type.
/// * A name no Silk port type has is an error, not a pass: a typo in a
///   declaration should be refused here, not silently accepted.
pub fn validate(port_type: &str, value: &Value) -> Result<(), PortError> {
    let rule: fn(&Value) -> Result<(), String> = match port_type {
        "model_handle" => model_handle,
        "embedder_model" => embedder_model,
        "endpoint" => endpoint,
        "silk_toolbox" => silk_toolbox,
        "silk_toolset" => silk_toolset,
        "silk_role" => silk_role,
        "silk_workers" => silk_workers,
        "agent_message" => agent_message,
        "file_permissions" => file_permissions,
        "dirpath_list" => dirpath_list,
        "toolchains" => toolchains,
        "mcp_servers" => mcp_servers,
        "silk_plan" => silk_plan,
        "silk_classifier" => silk_classifier,
        "classifier_model" => classifier_model,
        "okf_graph" => okf_graph,
        "onnx_embedder" => onnx_embedder,
        "reranker_model" => reranker_model,
        "image_model" => image_model,
        "bobine_settings" => bobine_settings,
        "events" => events,
        "gen_params" => gen_params,
        "pool_info" => pool_info,
        "silk_workspace" => silk_workspace,
        _ => return Err(PortError::unknown(port_type)),
    };
    rule(value).map_err(|message| PortError::new(port_type, message))
}

/// `silk_workspace`: the project, worktree folder, branch and whether the
/// worktree is shared. A Workspace node makes one; a ToolBox and a coding agent
/// accept it.
fn silk_workspace(value: &Value) -> Result<(), String> {
    let Some(map) = wired(value, "silk_workspace")? else {
        return Ok(());
    };
    let text = |key: &str| -> Result<(), String> {
        let present = map.get(key).and_then(Value::as_str).is_some_and(|text| !text.trim().is_empty());
        if present {
            Ok(())
        } else {
            Err(format!("needs \"{key}\": wire a Workspace node"))
        }
    };
    text("project")?;
    text("folder")?;
    text("branch")?;
    if map.get("shared").is_some_and(Value::is_boolean) {
        Ok(())
    } else {
        Err("needs \"shared\": wire a Workspace node".to_string())
    }
}

/// Whether *name* is one of Silk's port types (`model_handle`, …).
pub fn is_silk_port_type(name: &str) -> bool {
    silk_wire::ports::port_type(name).is_some()
}

/// *value* as a map, when it is one.
fn map(value: &Value) -> Option<&Map<String, Value>> {
    match value {
        Value::Object(map) => Some(map),
        _ => None,
    }
}

/// Whether nothing is wired on a *map* port: `Null`, or the empty map a port's
/// `default()` returns (Python's `model_handle` comment says why: refusing them
/// would make the type call every disconnected instance of itself invalid).
fn absent(value: &Value) -> bool {
    match value {
        Value::Null => true,
        Value::Object(map) => map.is_empty(),
        _ => false,
    }
}

/// The same for a *list* port: `Null`, or the empty list. An empty map is not
/// the absence of a list — Python's `dirpath_list` refused `{}` too.
fn absent_list(value: &Value) -> bool {
    match value {
        Value::Null => true,
        Value::Array(items) => items.is_empty(),
        _ => false,
    }
}

/// Python's truthiness of a JSON value: `""`, `0`, `false`, `null`, `[]` and `{}`
/// are false, everything else true.
///
/// The one home of the rule. Every kind that reads an untyped wire asks it (an
/// event's `type`, a handle's `backend`, a plan's `error`) and so does every
/// validator here, because "a required key is populated" *is* Python's `if
/// value`. A number that is not a non-zero float — `serde_json` can hold one
/// only with `arbitrary_precision`, which this workspace does not enable — is
/// false, which is the reading `if value` gives it too.
pub fn truthy(value: &Value) -> bool {
    match value {
        Value::Null | Value::Bool(false) => false,
        Value::Bool(true) => true,
        Value::String(text) => !text.is_empty(),
        Value::Number(number) => number.as_f64().is_some_and(|value| value != 0.0),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

/// Whether *key* of *map* is there **and** true: Python's `if d.get(key)`.
///
/// The field spelling of [`truthy`], which is how every `d.get("type")` test in
/// Python was written — and a missing key is false, as `None` is.
pub fn truthy_field(map: &Map<String, Value>, key: &str) -> bool {
    map.get(key).is_some_and(truthy)
}

/// The string *key* holds, when it holds one.
fn text<'a>(map: &'a Map<String, Value>, key: &str) -> Option<&'a str> {
    match map.get(key) {
        Some(Value::String(text)) => Some(text.as_str()),
        _ => None,
    }
}

/// A populated value that is not a map: the error every map-shaped port shares.
fn not_a_map(port: &str, value: &Value) -> String {
    format!("needs a map, got {}; {port}", kind_of(value))
}

/// A populated value as the map its rule asks about, or `None` when nothing is
/// wired — the first two lines of every map-shaped rule here, in one place.
fn wired<'a>(value: &'a Value, port: &str) -> Result<Option<&'a Map<String, Value>>, String> {
    if absent(value) {
        return Ok(None);
    }
    let Some(map) = map(value) else {
        return Err(not_a_map(port, value));
    };
    Ok(Some(map))
}

/// *map* must carry something in *key*; *message* is the fix, which already
/// names the node that makes one.
fn needs(map: &Map<String, Value>, key: &str, message: &str) -> Result<(), String> {
    if truthy_field(map, key) {
        Ok(())
    } else {
        Err(message.to_string())
    }
}

/// *map* must carry a list in *key*; *message* is the fix.
fn needs_list(map: &Map<String, Value>, key: &str, message: &str) -> Result<(), String> {
    if map.get(key).is_some_and(Value::is_array) {
        Ok(())
    } else {
        Err(message.to_string())
    }
}

/// Walk a list of specs, refusing the first entry that is not a map and handing
/// each one to *check*: the loop `silk_workers` and `toolchains` share.
///
/// *outside* words the refusal of the list itself and *entry* the refusal of one
/// entry; both are given the kind of value that was there instead.
fn spec_list<F>(
    value: &Value,
    outside: impl FnOnce(&str) -> String,
    entry: impl Fn(usize, &str) -> String,
    check: F,
) -> Result<(), String>
where
    F: Fn(&Map<String, Value>, usize) -> Result<(), String>,
{
    if absent_list(value) {
        return Ok(());
    }
    let Value::Array(items) = value else {
        return Err(outside(kind_of(value)));
    };
    for (index, item) in items.iter().enumerate() {
        let Some(spec) = map(item) else {
            return Err(entry(index, kind_of(item)));
        };
        check(spec, index)?;
    }
    Ok(())
}

/// `model_handle`: a chat model, as `silk-models` defines one (§5.2).
///
/// An empty map passes (Python's `default()`), so does `None` — refusing them
/// would make the type call every disconnected instance of itself invalid. A
/// populated value must be one the registry can start something from: it
/// deserializes as [`ModelHandle`] (whose own `route` is what names a pool, an
/// endpoint or a chain) **and** [`ModelHandle::is_wired`] answers yes. The old
/// rule read `backend`/`model`/`pool` off a Python dict; the descriptor that
/// replaced that dict carries the route instead, and `"route"` is the key a
/// person wiring the graph has to see named.
fn model_handle(value: &Value) -> Result<(), String> {
    if absent(value) {
        return Ok(());
    }
    if map(value).is_none() {
        return Err(not_a_map("model_handle", value));
    }
    let handle: ModelHandle = serde_json::from_value(value.clone())
        .map_err(|error| format!("{MODEL_HANDLE_SHAPE} (this value is not one: {error})"))?;
    if !handle.is_wired() {
        return Err(format!("{MODEL_HANDLE_SHAPE} (this one names no model)"));
    }
    Ok(())
}

/// What a populated `model_handle` needs, and which node makes one.
const MODEL_HANDLE_SHAPE: &str =
    "needs a ModelHandle with \"route\" (\"pool\", \"endpoint\", or \"chain\"); wire a GGUF Loader or a \
     Model node";

/// `embedder_model`: an embedding model, described rather than loaded.
///
/// Both producers name the same three things — the `backend` that runs it
/// (`onnx` for the ONNX Loader's Embedding role, `gguf` for the Embedder
/// Loader), the `role` that says what it is for, and the `pool` lease a sidecar
/// is asked for — and the Knowledge Graph reads exactly those. An `onnx` lease
/// is a map and a `gguf` one is the pool's id, so `pool` is asked only to be
/// populated.
fn embedder_model(value: &Value) -> Result<(), String> {
    if absent(value) {
        return Ok(());
    }
    let Some(map) = map(value) else {
        return Err(not_a_map("embedder_model", value));
    };
    const FIX: &str = "wire the ONNX Loader's Embedding role, or an Embedder Loader";
    if !matches!(text(map, "backend"), Some("onnx" | "gguf")) {
        return Err(format!("needs \"backend\": \"onnx\" or \"gguf\"; {FIX}"));
    }
    if text(map, "role") != Some("embedding") {
        return Err(format!(
            "needs \"role\": \"embedding\" (a chat model belongs on \"model_handle\"); {FIX}"
        ));
    }
    if !truthy_field(map, "pool") {
        return Err(format!("needs \"pool\" (the lease the embedder is asked for); {FIX}"));
    }
    Ok(())
}

/// `silk_toolbox`: a populated value is a spec rebuilt from its recipe (§5.1).
fn silk_toolbox(value: &Value) -> Result<(), String> {
    recipe(value, "silk_toolbox", "a Silk ToolBox node")
}

/// `silk_toolset`: the same shape as a toolbox, with the selection on top.
fn silk_toolset(value: &Value) -> Result<(), String> {
    recipe(value, "silk_toolset", "a Silk ToolSet node")
}

/// Both builds are "a recipe, not a live registry" (§5.1).
fn recipe(value: &Value, port: &str, node: &str) -> Result<(), String> {
    if absent(value) {
        return Ok(());
    }
    let Some(map) = map(value) else {
        return Err(not_a_map(port, value));
    };
    if !map.contains_key("recipe") {
        return Err(format!("needs \"recipe\" (the build recipe it is rebuilt from); wire {node}"));
    }
    Ok(())
}

/// `silk_role`: Python asked for `id` and `selector`; a `RoleSpec` has `name`
/// and `toolset` (§5.1).
fn silk_role(value: &Value) -> Result<(), String> {
    let Some(map) = wired(value, "silk_role")? else {
        return Ok(());
    };
    needs(map, "name", "needs \"name\" (the role's id); wire a Silk Role node")?;
    if !map.contains_key("toolset") {
        return Err("needs \"toolset\" (what the role may use); wire a Silk ToolSet node into it".into());
    }
    Ok(())
}

/// `silk_workers`: a chain of worker specs, each with a `model` (Python's
/// `model_handle` attribute).
fn silk_workers(value: &Value) -> Result<(), String> {
    spec_list(
        value,
        |kind| format!("needs a list of worker specs, got {kind}; chain Worker nodes into the Orchestrator"),
        |index, kind| format!("needs a worker spec at [{index}], got {kind}; chain a Worker node"),
        |spec, index| {
            if spec.get("kind").and_then(Value::as_str) == Some("acp") || spec.contains_key("model") {
                return Ok(());
            }
            Err(format!(
                "needs a \"model\" in the worker spec at [{index}]; wire a model into that Worker node"
            ))
        },
    )
}

/// `agent_message`: Python required `"content" in v` and had no empty case — its
/// default is `None`, so an empty map is not the absence.
fn agent_message(value: &Value) -> Result<(), String> {
    if value.is_null() {
        return Ok(());
    }
    let Some(map) = map(value) else {
        return Err(not_a_map("agent_message", value));
    };
    if !map.contains_key("content") {
        return Err("needs \"content\" (a message with none is not a message); wire an Agent's outbox".into());
    }
    Ok(())
}

/// `file_permissions`: Python's `FileGrants.is_valid`, which is a Pydantic
/// validation of `{root, roots, entries}` with `mode` in three values and extra
/// keys ignored (D17). `{}` is valid — an empty grant grants nothing — and a
/// non-map is not.
fn file_permissions(value: &Value) -> Result<(), String> {
    if value.is_null() {
        return Ok(());
    }
    let Some(grants) = map(value) else {
        return Err(format!("needs a grant map, got {}; wire a File Permission node", kind_of(value)));
    };
    const SHAPE: &str = "needs a grant map {\"root\", \"roots\", \"entries\": [{\"path\", \"mode\"}]} \
                         with mode blocked, read or read_write; wire a File Permission node";
    if let Some(root) = grants.get("root") {
        if !matches!(root, Value::String(_) | Value::Null) {
            return Err(format!("{SHAPE} (\"root\" is {}, not text)", kind_of(root)));
        }
    }
    if let Some(roots) = grants.get("roots") {
        match roots {
            Value::Null => {}
            Value::Array(items) if items.iter().all(Value::is_string) => {}
            other => return Err(format!("{SHAPE} (\"roots\" is {}, not a list of paths)", kind_of(other))),
        }
    }
    let Some(entries) = grants.get("entries") else {
        return Ok(());
    };
    let Value::Array(entries) = entries else {
        return Err(format!("{SHAPE} (\"entries\" is {}, not a list)", kind_of(entries)));
    };
    for (index, entry) in entries.iter().enumerate() {
        let Some(entry) = map(entry) else {
            return Err(format!("{SHAPE} (entry {index} is {}, not a map)", kind_of(entry)));
        };
        let path = entry.get("path");
        if !path.is_some_and(text_is_not_blank) {
            return Err(format!("{SHAPE} (entry {index} needs a non-blank \"path\")"));
        }
        if let Some(mode) = entry.get("mode") {
            let known = matches!(mode, Value::String(mode)
                if matches!(mode.as_str(), "blocked" | "read" | "read_write"));
            if !known {
                return Err(format!("{SHAPE} (entry {index} has mode {mode}, which is none of the three)"));
            }
        }
    }
    Ok(())
}

/// Whether *value* is text with something in it.
fn text_is_not_blank(value: &Value) -> bool {
    matches!(value, Value::String(text) if !text.trim().is_empty())
}

/// `dirpath_list`: a list of folder paths; `[]` and `None` pass.
fn dirpath_list(value: &Value) -> Result<(), String> {
    if absent_list(value) {
        return Ok(());
    }
    let Value::Array(items) = value else {
        return Err(format!(
            "needs a list of folder paths, got {}; wire a Folder List or a Path node",
            kind_of(value)
        ));
    };
    for (index, item) in items.iter().enumerate() {
        if !item.is_string() {
            return Err(format!(
                "needs a folder path at [{index}], got {}; wire a Folder List or a Path node",
                kind_of(item)
            ));
        }
    }
    Ok(())
}

/// `toolchains`: a list of configured executables, each with an `executable`.
fn toolchains(value: &Value) -> Result<(), String> {
    spec_list(
        value,
        |kind| format!("needs a list of toolchain specs, got {kind}; wire a Toolchain node"),
        |index, kind| format!("needs a toolchain spec at [{index}], got {kind}; wire a Toolchain node"),
        |spec, index| {
            if truthy_field(spec, "executable") {
                return Ok(());
            }
            Err(format!(
                "needs an \"executable\" in the toolchain spec at [{index}]; select it on the Toolchain node"
            ))
        },
    )
}

/// `mcp_servers`: a bundle of sessions, each owned by its node (D19–D21).
fn mcp_servers(value: &Value) -> Result<(), String> {
    let Some(map) = wired(value, "mcp_servers")? else {
        return Ok(());
    };
    needs_list(
        map,
        "servers",
        "needs \"servers\" (the sessions the bundle carries); wire an MCP Server or an MCP \
         Aggregator node",
    )
}

/// `silk_plan`: any map names a plan (Python: `isinstance(v, dict)`); `None`
/// passes, and so does an empty map — a plan node that has not run yet.
fn silk_plan(value: &Value) -> Result<(), String> {
    if absent(value) {
        return Ok(());
    }
    if map(value).is_some() {
        return Ok(());
    }
    Err(format!(
        "needs a map naming the plan [root, db_path, plan_id, label], got {}; wire a Silk Plan node",
        kind_of(value)
    ))
}

/// `silk_classifier`: the chain of backends and the question (D-S8).
fn silk_classifier(value: &Value) -> Result<(), String> {
    let Some(map) = wired(value, "silk_classifier")? else {
        return Ok(());
    };
    needs_list(
        map,
        "chain",
        "needs \"chain\" (the decision backends, in order); wire Classifier Loaders into a Silk \
         Classifier node",
    )?;
    if !map.contains_key("spec") {
        return Err("needs \"spec\" (the question it answers); set it on the Silk Classifier node".into());
    }
    Ok(())
}

/// `classifier_model`: a typed-question backend, never a chat client — stricter
/// than `model_handle` on purpose (Python's comment).
fn classifier_model(value: &Value) -> Result<(), String> {
    if absent(value) {
        return Ok(());
    }
    let Some(map) = map(value) else {
        return Err(not_a_map("classifier_model", value));
    };
    const FIX: &str = "wire a Classifier Loader or a Jev Loader";
    if text(map, "backend") != Some("systemone") {
        return Err(format!("needs \"backend\": \"systemone\"; {FIX}"));
    }
    if text(map, "role") != Some("decision") {
        return Err(format!("needs \"role\": \"decision\" (it answers questions, it never chats); {FIX}"));
    }
    if !(map.contains_key("pool") || map.contains_key("url")) {
        return Err(format!("needs \"pool\" or \"url\" (where it runs); {FIX}"));
    }
    Ok(())
}

/// `okf_graph`: a served knowledge graph, named by its database (§5.1: the
/// daemon's URL is *not* stored, it changes per process).
fn okf_graph(value: &Value) -> Result<(), String> {
    if absent(value) {
        return Ok(());
    }
    let Some(map) = map(value) else {
        return Err(not_a_map("okf_graph", value));
    };
    if !truthy_field(map, "db_path") {
        return Err("needs \"db_path\" (the database it serves); wire a brocart.knowledge_graph node".into());
    }
    Ok(())
}

/// `onnx_embedder`: a description, never a loaded model (§5.1).
fn onnx_embedder(value: &Value) -> Result<(), String> {
    if absent(value) {
        return Ok(());
    }
    let Some(map) = map(value) else {
        return Err(not_a_map("onnx_embedder", value));
    };
    if text(map, "runtime") != Some("embroider") {
        return Err(
            "needs \"runtime\": \"embroider\" (it is loaded by okf serve, never here); wire an ONNX \
             Loader"
                .into(),
        );
    }
    if text(map, "role") != Some("embedding") {
        return Err("needs \"role\": \"embedding\"; set the role on the ONNX Loader".into());
    }
    Ok(())
}

/// `reranker_model`: typed by role, not by runtime, so one port takes the
/// cross-encoder, a lazy server pool or an external `/v1/rerank` host.
fn reranker_model(value: &Value) -> Result<(), String> {
    if absent(value) {
        return Ok(());
    }
    let Some(map) = map(value) else {
        return Err(not_a_map("reranker_model", value));
    };
    const FIX: &str = "wire a Reranker Loader, the ONNX Loader's Rerank role, or a rerank host";
    if text(map, "role") != Some("rerank") {
        return Err(format!("needs \"role\": \"rerank\"; {FIX}"));
    }
    let ok = match text(map, "runtime") {
        Some("embroider") => true,
        Some("gguf" | "onnx") => map.get("pool").is_some_and(|pool| !pool.is_null()),
        Some("external") => truthy_field(map, "endpoint_url"),
        _ => false,
    };
    if !ok {
        return Err(format!(
            "needs \"runtime\": \"embroider\", a \"pool\" for a gguf/onnx runtime, or an \
             \"endpoint_url\" for an external one; {FIX}"
        ));
    }
    Ok(())
}

/// `image_model`: the vision role, with the text model whose vectors it shares.
fn image_model(value: &Value) -> Result<(), String> {
    if absent(value) {
        return Ok(());
    }
    let Some(map) = map(value) else {
        return Err(not_a_map("image_model", value));
    };
    const FIX: &str = "wire the ONNX Loader's Vision role";
    if text(map, "role") != Some("vision") {
        return Err(format!("needs \"role\": \"vision\"; {FIX}"));
    }
    if !(map.get("pool").is_some_and(|pool| !pool.is_null()) || truthy_field(map, "endpoint_url")) {
        return Err(format!("needs a \"pool\" or an \"endpoint_url\" (where it runs); {FIX}"));
    }
    Ok(())
}

/// `bobine_settings`: plain data for the converter, `None`/any map.
fn bobine_settings(value: &Value) -> Result<(), String> {
    if value.is_null() || map(value).is_some() {
        return Ok(());
    }
    Err(format!("needs converter settings, got {}; wire a Converter Settings node", kind_of(value)))
}

/// `endpoint`: provider info; nothing is probed until a model asks (§5.1).
fn endpoint(value: &Value) -> Result<(), String> {
    let Some(map) = wired(value, "endpoint")? else {
        return Ok(());
    };
    needs(map, "provider", "needs \"provider\" (which API it speaks); wire an Endpoint node")?;
    needs(map, "base_url", "needs \"base_url\" (where it answers); wire an Endpoint node")?;
    Ok(())
}

/// `events`: a plain `dict` wire in Python, so "a map" is the whole rule.
fn events(value: &Value) -> Result<(), String> {
    if value.is_null() || map(value).is_some() {
        return Ok(());
    }
    Err(format!(
        "needs an event map (one with a \"type\"), got {}; wire an Agent's \"events\" output",
        kind_of(value)
    ))
}

/// `gen_params`: a plain `dict` wire in Python, so "a map" is the whole rule.
fn gen_params(value: &Value) -> Result<(), String> {
    if value.is_null() || map(value).is_some() {
        return Ok(());
    }
    Err(format!("needs generation parameters, got {}; wire an Inference Settings node", kind_of(value)))
}

/// `pool_info`: a plain `dict` wire in Python, so "a map" is the whole rule.
fn pool_info(value: &Value) -> Result<(), String> {
    if value.is_null() || map(value).is_some() {
        return Ok(());
    }
    Err(format!(
        "needs a pool-status map (one with \"pools\"), got {}; read it from the runtime's status",
        kind_of(value)
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn every_port_type_has_a_rule_and_nothing_else_does() {
        for port in silk_wire::ports::PORT_TYPES {
            validate(port.name, &Value::Null).unwrap_or_else(|error| {
                panic!("{error}");
            });
        }
        let error = validate("gguf_model", &Value::Null).unwrap_err();
        assert_eq!(error.to_string(), "gguf_model is not a Silk port type; silk-wire registers 24 of them");
        assert!(is_silk_port_type("model_handle"));
        assert!(is_silk_port_type("embedder_model"));
        assert!(!is_silk_port_type("gguf_model"));
    }

    /// A pool handle, as `silk-models` writes one on the wire.
    fn pool_handle() -> Value {
        serde_json::to_value(silk_models::ModelHandle::pool("gguf:qwen3-8b", None)).unwrap()
    }

    /// An endpoint handle, as `silk-models` writes one on the wire.
    fn endpoint_handle() -> Value {
        let handle = silk_models::ModelHandle::endpoint(
            silk_models::endpoint::EndpointSpec::openai("http://localhost:1234"),
            "gpt-4o",
        );
        serde_json::to_value(handle).unwrap()
    }

    #[test]
    fn a_model_handle_is_wired_silk_models_descriptor_and_nothing_else() {
        for handle in [pool_handle(), endpoint_handle(), {
            // A successor is a chain of one step, which is still a chat model.
            let mut handle = silk_models::ModelHandle::pool("gguf:a", None);
            handle.successor = Some(Box::new(silk_models::ModelHandle::pool("gguf:b", None)));
            serde_json::to_value(handle).unwrap()
        }] {
            assert_eq!(validate("model_handle", &handle), Ok(()), "{handle}");
        }
        // Absence, in both spellings a port's own default takes.
        assert_eq!(validate("model_handle", &Value::Null), Ok(()));
        assert_eq!(validate("model_handle", &json!({})), Ok(()));

        // The shape that used to pass: Python's dict, which is not a ModelHandle.
        let error = validate("model_handle", &json!({"backend": "gguf", "pool": "gguf:qwen3"})).unwrap_err();
        assert_eq!(error.port, "model_handle");
        assert!(error.message.starts_with("needs a ModelHandle with \"route\""), "{error}");

        // A route that names nothing is a descriptor nothing can run.
        let empty_pool = json!({"route": {"route": "pool", "pool": ""}, "alias": "a"});
        let error = validate("model_handle", &empty_pool).unwrap_err();
        assert!(error.message.contains("names no model"), "{error}");
        let empty_chain = json!({"route": {"route": "chain"}});
        assert!(validate("model_handle", &empty_chain).is_err(), "an empty chain names nothing");

        // A route this build does not know, and a value that is not a map.
        let unknown = json!({"route": {"route": "telepathy", "pool": "p"}});
        let error = validate("model_handle", &unknown).unwrap_err();
        assert!(error.message.contains("is not one"), "{error}");
        assert_eq!(
            validate("model_handle", &json!("gguf:qwen3")).unwrap_err().message,
            "needs a map, got text; model_handle"
        );
    }

    #[test]
    fn an_embedder_model_needs_its_backend_role_and_pool() {
        // What each producer emits: the ONNX Loader's Embedding role, then the
        // Embedder Loader's GGUF file.
        let onnx = json!({"backend": "onnx", "role": "embedding",
                          "pool": {"runtime": "embroider", "model_id": "google/embeddinggemma-2"},
                          "model": "google/embeddinggemma-2", "model_id": "google/embeddinggemma-2",
                          "dim": 768});
        assert_eq!(validate("embedder_model", &onnx), Ok(()));
        let gguf = json!({"backend": "gguf", "role": "embedding", "pool": "gguf:qwen3-embedding-0.6b",
                          "model_path": "C:/models/qwen3-embedding-0.6b.gguf", "prefixes": "auto"});
        assert_eq!(validate("embedder_model", &gguf), Ok(()));
        // Absence passes; `{}` is a fresh port.
        assert_eq!(validate("embedder_model", &Value::Null), Ok(()));
        assert_eq!(validate("embedder_model", &json!({})), Ok(()));

        let no_backend = json!({"role": "embedding", "pool": "gguf:x"});
        assert!(validate("embedder_model", &no_backend)
            .unwrap_err()
            .message
            .contains("\"onnx\" or \"gguf\""));
        let chat_backend = json!({"backend": "openai", "role": "embedding", "pool": "gguf:x"});
        assert!(validate("embedder_model", &chat_backend).is_err(), "a hosted chat backend embeds nothing");
        // A chat handle, which is exactly what this port exists to refuse.
        let chat = json!({"backend": "gguf", "pool": "gguf:qwen3-8b"});
        let error = validate("embedder_model", &chat).unwrap_err();
        assert!(error.message.contains("\"role\": \"embedding\""), "{error}");
        // The right role with no lease behind it.
        let no_pool = json!({"backend": "gguf", "role": "embedding", "pool": Value::Null});
        let error = validate("embedder_model", &no_pool).unwrap_err();
        assert!(error.message.contains("\"pool\""), "{error}");
        assert_eq!(
            validate("embedder_model", &json!(["gguf"])).unwrap_err().message,
            "needs a map, got a list; embedder_model"
        );
    }

    #[test]
    fn python_truthiness_is_kept_for_the_keys_that_used_it() {
        for false_value in [Value::Null, json!(false), json!(""), json!(0), json!(0.0), json!([]), json!({})]
        {
            assert!(!truthy(&false_value), "{false_value} is falsy in Python");
        }
        for true_value in [json!(true), json!("openai"), json!(1), json!(1.5), json!([0]), json!({"a": 1})] {
            assert!(truthy(&true_value), "{true_value} is truthy in Python");
        }
    }

    #[test]
    fn a_missing_field_is_false_and_a_present_one_is_its_own_answer() {
        let map = json!({"or_empty": "", "or_text": "x", "zero": 0}).as_object().cloned().unwrap();
        assert!(!truthy_field(&map, "absent"), "a key that is not there is Python's None");
        assert!(!truthy_field(&map, "or_empty"));
        assert!(!truthy_field(&map, "zero"));
        assert!(truthy_field(&map, "or_text"));
    }
}
