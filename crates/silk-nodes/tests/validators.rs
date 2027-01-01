// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! One test per port validator (SILK_RUST_PLAN §5.3).
//!
//! Every test has the same two halves, because every rule has the same two
//! sentence: **absence passes** (an empty map, an unwired `null`), and only a
//! populated value is held to its shape — with a message that names the fix.

use serde_json::json;
use silk_nodes::ports::validate;
use silk_nodes::{validate as kernel_validate, PortError};

/// The fix a *refused* value names, or a panic explaining why nothing was refused.
fn refusal(port: &str, value: serde_json::Value) -> String {
    match validate(port, &value) {
        Ok(()) => panic!("{port} accepted {value}, which it must not"),
        Err(error) => {
            assert_eq!(error.port, port, "{error}");
            error.message
        }
    }
}

/// The value passed, or a panic with the message that refused it.
fn passes(port: &str, value: serde_json::Value) {
    if let Err(error) = validate(port, &value) {
        panic!("{port} refused {value}: {error}");
    }
}

/// A pool route, as the GGUF Loader writes one.
fn pool_handle() -> serde_json::Value {
    let handle = silk_models::ModelHandle::pool("gguf:p1", Some("C:/models/qwen3-8b.gguf".into()));
    serde_json::to_value(handle).unwrap()
}

/// An endpoint route, as the three remote kinds write one.
fn endpoint_handle() -> serde_json::Value {
    let spec = silk_models::EndpointSpec::openai("http://localhost:1234");
    serde_json::to_value(silk_models::ModelHandle::endpoint(spec, "gpt-4o")).unwrap()
}

#[test]
fn model_handle() {
    // Absence, in both spellings a port's own default takes.
    passes("model_handle", json!(null));
    passes("model_handle", json!({}));
    // The two canonical routes, and a chain of one step.
    passes("model_handle", pool_handle());
    passes("model_handle", endpoint_handle());
    let mut chained = silk_models::ModelHandle::pool("gguf:a", None);
    chained.successor = Some(Box::new(silk_models::ModelHandle::pool("gguf:b", None)));
    passes("model_handle", serde_json::to_value(chained).unwrap());

    // Python's dict is not a ModelHandle: it has no route, so it names nothing.
    let message = refusal("model_handle", json!({"backend": "gguf", "pool": "p1"}));
    assert!(message.contains("needs a ModelHandle with \"route\""), "{message}");
    assert!(message.contains("wire a GGUF Loader or a Model node"), "{message}");
    assert!(message.contains("names no model"), "the reason is named: {message}");
    // A route that names nothing is a descriptor nothing can run.
    let message = refusal("model_handle", json!({"route": {"route": "pool", "pool": ""}}));
    assert!(message.contains("names no model"), "{message}");
    let message = refusal(
        "model_handle",
        json!({"route": {"route": "endpoint", "provider": "custom", "base_url": ""}}),
    );
    assert!(message.contains("names no model"), "{message}");
    // A `route: chain` value cannot be read at all — an internally tagged enum
    // cannot tag a sequence — which is why the kinds write a chain as linked
    // successors instead (`kinds::model_wire`'s module note).
    assert!(refusal("model_handle", json!({"route": {"route": "chain"}})).contains("is not one"));
    // A route this build does not know, and a value that is not a map.
    assert!(
        refusal("model_handle", json!({"route": {"route": "telepathy", "pool": "p"}})).contains("is not one")
    );
    assert!(refusal("model_handle", json!("x")).contains("needs a map"));
}

#[test]
fn embedder_model() {
    passes("embedder_model", json!(null));
    passes("embedder_model", json!({}));
    // The ONNX Loader's Embedding role: a lease map under `pool`.
    passes(
        "embedder_model",
        json!({"backend": "onnx", "role": "embedding",
               "pool": {"runtime": "embroider", "model_id": "google/embeddinggemma-2"},
               "model": "google/embeddinggemma-2", "model_id": "google/embeddinggemma-2", "dim": 768}),
    );
    // The Embedder Loader's GGUF file: the pool's id under `pool`.
    passes(
        "embedder_model",
        json!({"backend": "gguf", "role": "embedding", "pool": "gguf:qwen3-embedding-0.6b",
               "model_path": "C:/models/qwen3-embedding-0.6b.gguf", "prefixes": "auto"}),
    );

    let message = refusal("embedder_model", json!({"role": "embedding", "pool": "gguf:x"}));
    assert!(message.contains("needs \"backend\": \"onnx\" or \"gguf\""), "{message}");
    assert!(message.contains("wire the ONNX Loader's Embedding role, or an Embedder Loader"), "{message}");
    // A chat backend embeds nothing.
    assert!(refusal("embedder_model", json!({"backend": "openai", "role": "embedding", "pool": "gguf:x"}))
        .contains("needs \"backend\""));
    // The role is what separates an embedder from a chat model.
    let message = refusal("embedder_model", json!({"backend": "gguf", "pool": "gguf:qwen3-8b"}));
    assert!(message.contains("needs \"role\": \"embedding\""), "{message}");
    assert!(message.contains("a chat model belongs on \"model_handle\""), "{message}");
    // The right role with no lease behind it.
    let message = refusal("embedder_model", json!({"backend": "gguf", "role": "embedding", "pool": null}));
    assert!(message.contains("needs \"pool\""), "{message}");
    assert!(refusal("embedder_model", json!(["gguf"])).contains("needs a map"));
}

#[test]
fn endpoint() {
    passes("endpoint", json!(null));
    passes("endpoint", json!({}));
    passes("endpoint", json!({"provider": "openai", "base_url": "https://api.example"}));
    assert!(refusal("endpoint", json!({"base_url": "https://x"})).contains("needs \"provider\""));
    let message = refusal("endpoint", json!({"provider": "openai", "base_url": ""}));
    assert!(message.contains("needs \"base_url\""), "{message}");
    assert!(message.contains("wire an Endpoint node"), "{message}");
}

#[test]
fn silk_toolbox() {
    passes("silk_toolbox", json!(null));
    passes("silk_toolbox", json!({}));
    passes("silk_toolbox", json!({"recipe": {"roots": []}}));
    let message = refusal("silk_toolbox", json!({"tools": []}));
    assert!(message.contains("needs \"recipe\""), "{message}");
    assert!(message.contains("wire a Silk ToolBox node"), "{message}");
    assert!(refusal("silk_toolbox", json!(3)).contains("needs a map"));
}

#[test]
fn silk_toolset() {
    passes("silk_toolset", json!(null));
    passes("silk_toolset", json!({}));
    passes("silk_toolset", json!({"recipe": {}, "selection": []}));
    let message = refusal("silk_toolset", json!({"selection": []}));
    assert!(message.contains("needs \"recipe\""), "{message}");
    assert!(message.contains("wire a Silk ToolSet node"), "{message}");
}

#[test]
fn silk_role() {
    passes("silk_role", json!(null));
    passes("silk_role", json!({}));
    passes("silk_role", json!({"name": "reviewer", "toolset": {"recipe": {}}}));
    assert!(refusal("silk_role", json!({"toolset": {}})).contains("needs \"name\""));
    let message = refusal("silk_role", json!({"name": "reviewer"}));
    assert!(message.contains("needs \"toolset\""), "{message}");
    assert!(message.contains("wire a Silk ToolSet node into it"), "{message}");
}

#[test]
fn silk_workers() {
    passes("silk_workers", json!(null));
    passes("silk_workers", json!([]));
    passes("silk_workers", json!([{"name": "w", "model": {"backend": "gguf"}}]));
    let message = refusal("silk_workers", json!([{"name": "w"}]));
    assert!(message.contains("needs a \"model\" in the worker spec at [0]"), "{message}");
    let message = refusal("silk_workers", json!({}));
    assert!(message.contains("needs a list of worker specs"), "{message}");
    assert!(message.contains("chain Worker nodes"), "{message}");
    // Absence is `null` or `[]`, never `{}` (Python asked for a list/tuple).
    passes("silk_workers", json!([]));
}

#[test]
fn agent_message() {
    passes("agent_message", json!(null));
    passes("agent_message", json!({"content": "hi", "sender": "a"}));
    // Python required "content" in the map, so an empty one is not the absence.
    let message = refusal("agent_message", json!({}));
    assert!(message.contains("needs \"content\""), "{message}");
    assert!(message.contains("wire an Agent's outbox"), "{message}");
    assert!(refusal("agent_message", json!("hi")).contains("needs a map"));
}

#[test]
fn file_permissions() {
    passes("file_permissions", json!(null));
    passes("file_permissions", json!({}));
    passes(
        "file_permissions",
        json!({"root": "/w", "roots": ["/w"], "entries": [{"path": "/w", "mode": "read"}]}),
    );
    passes("file_permissions", json!({"entries": [{"path": "/w"}, {"path": "/w/x", "mode": "blocked"}]}));
    // Extra keys are ignored, as Pydantic ignores them (D17).
    passes("file_permissions", json!({"roots": [], "note": "kept"}));

    let message = refusal("file_permissions", json!("x"));
    assert!(message.contains("wire a File Permission node"), "{message}");
    assert!(refusal("file_permissions", json!({"root": 5})).contains("\"root\" is an integer"));
    assert!(refusal("file_permissions", json!({"roots": [5]}))
        .contains("\"roots\" is a list, not a list of paths"));
    assert!(refusal("file_permissions", json!({"entries": [{"path": "  "}]}))
        .contains("needs a non-blank \"path\""));
    assert!(refusal("file_permissions", json!({"entries": [{"path": "/x", "mode": "write"}]}))
        .contains("which is none of the three"));
    assert!(refusal("file_permissions", json!({"entries": "x"})).contains("not a list"));
}

#[test]
fn dirpath_list() {
    passes("dirpath_list", json!(null));
    passes("dirpath_list", json!([]));
    passes("dirpath_list", json!(["/a", "/b"]));
    let message = refusal("dirpath_list", json!("/a"));
    assert!(message.contains("needs a list of folder paths"), "{message}");
    assert!(message.contains("wire a Folder List or a Path node"), "{message}");
    let message = refusal("dirpath_list", json!(["a", 2]));
    assert!(message.contains("needs a folder path at [1], got an integer"), "{message}");
    // An empty map is not the absence of a list.
    assert!(refusal("dirpath_list", json!({})).contains("needs a list of folder paths"));
}

#[test]
fn toolchains() {
    passes("toolchains", json!(null));
    passes("toolchains", json!([]));
    passes("toolchains", json!([{"executable": "cargo", "version": "1.88"}]));
    let message = refusal("toolchains", json!([{"name": "cargo"}]));
    assert!(message.contains("needs an \"executable\" in the toolchain spec at [0]"), "{message}");
    assert!(message.contains("select it on the Toolchain node"), "{message}");
    assert!(refusal("toolchains", json!({})).contains("needs a list of toolchain specs"));
}

#[test]
fn mcp_servers() {
    passes("mcp_servers", json!(null));
    passes("mcp_servers", json!({}));
    passes("mcp_servers", json!({"servers": [{"node_uid": "u", "server_id": "s"}]}));
    let message = refusal("mcp_servers", json!({"disabled_tools": []}));
    assert!(message.contains("needs \"servers\""), "{message}");
    assert!(message.contains("wire an MCP Server or an MCP Aggregator node"), "{message}");
}

#[test]
fn silk_plan() {
    passes("silk_plan", json!(null));
    passes("silk_plan", json!({}));
    passes("silk_plan", json!({"root": "/w", "db_path": "/w/.silk/session.okf", "label": "plan-x"}));
    let message = refusal("silk_plan", json!(["plan-x"]));
    assert!(message.contains("needs a map naming the plan"), "{message}");
    assert!(message.contains("wire a Silk Plan node"), "{message}");
}

#[test]
fn silk_classifier() {
    passes("silk_classifier", json!(null));
    passes("silk_classifier", json!({}));
    passes("silk_classifier", json!({"chain": [{"backend": "systemone"}], "spec": {"q": "risk"}}));
    assert!(refusal("silk_classifier", json!({"spec": {}})).contains("needs \"chain\""));
    let message = refusal("silk_classifier", json!({"chain": []}));
    assert!(message.contains("needs \"spec\""), "{message}");
    assert!(message.contains("Silk Classifier node"), "{message}");
}

#[test]
fn classifier_model() {
    passes("classifier_model", json!(null));
    passes("classifier_model", json!({}));
    passes("classifier_model", json!({"backend": "systemone", "role": "decision", "pool": "p"}));
    passes("classifier_model", json!({"backend": "systemone", "role": "decision", "url": "https://x"}));
    assert!(refusal("classifier_model", json!({"role": "decision", "pool": "p"}))
        .contains("needs \"backend\": \"systemone\""));
    let message = refusal("classifier_model", json!({"backend": "systemone", "pool": "p"}));
    assert!(message.contains("needs \"role\": \"decision\""), "{message}");
    assert!(message.contains("wire a Classifier Loader or a Jev Loader"), "{message}");
    assert!(refusal("classifier_model", json!({"backend": "systemone", "role": "decision"}))
        .contains("needs \"pool\" or \"url\""));
}

#[test]
fn okf_graph() {
    passes("okf_graph", json!(null));
    passes("okf_graph", json!({}));
    passes("okf_graph", json!({"db_path": "/w/graph", "space": "default", "lane": "local"}));
    let message = refusal("okf_graph", json!({"space": "default"}));
    assert!(message.contains("needs \"db_path\""), "{message}");
    assert!(message.contains("wire a brocart.knowledge_graph node"), "{message}");
}

#[test]
fn onnx_embedder() {
    passes("onnx_embedder", json!(null));
    passes("onnx_embedder", json!({}));
    passes("onnx_embedder", json!({"runtime": "embroider", "role": "embedding", "device": "cpu"}));
    let message = refusal("onnx_embedder", json!({"role": "embedding"}));
    assert!(message.contains("needs \"runtime\": \"embroider\""), "{message}");
    assert!(message.contains("wire an ONNX Loader"), "{message}");
    assert!(refusal("onnx_embedder", json!({"runtime": "embroider", "role": "rerank"}))
        .contains("needs \"role\": \"embedding\""));
}

#[test]
fn reranker_model() {
    passes("reranker_model", json!(null));
    passes("reranker_model", json!({}));
    passes("reranker_model", json!({"role": "rerank", "runtime": "embroider"}));
    passes("reranker_model", json!({"role": "rerank", "runtime": "gguf", "pool": "p"}));
    passes("reranker_model", json!({"role": "rerank", "runtime": "onnx", "pool": "p"}));
    passes(
        "reranker_model",
        json!({"role": "rerank", "runtime": "external", "endpoint_url": "https://x/rerank"}),
    );
    assert!(refusal("reranker_model", json!({"runtime": "embroider"})).contains("needs \"role\": \"rerank\""));
    let message = refusal("reranker_model", json!({"role": "rerank", "runtime": "gguf"}));
    assert!(message.contains("needs \"runtime\": \"embroider\""), "{message}");
    assert!(message.contains("wire a Reranker Loader"), "{message}");
}

#[test]
fn image_model() {
    passes("image_model", json!(null));
    passes("image_model", json!({}));
    passes("image_model", json!({"role": "vision", "pool": "p", "text_partner": "t"}));
    passes("image_model", json!({"role": "vision", "endpoint_url": "https://x"}));
    assert!(refusal("image_model", json!({"pool": "p"})).contains("needs \"role\": \"vision\""));
    let message = refusal("image_model", json!({"role": "vision"}));
    assert!(message.contains("needs a \"pool\" or an \"endpoint_url\""), "{message}");
    assert!(message.contains("wire the ONNX Loader's Vision role"), "{message}");
}

#[test]
fn bobine_settings() {
    passes("bobine_settings", json!(null));
    passes("bobine_settings", json!({}));
    passes("bobine_settings", json!({"routing": "auto", "device": "cpu"}));
    let message = refusal("bobine_settings", json!(["auto"]));
    assert!(message.contains("needs converter settings"), "{message}");
    assert!(message.contains("wire a Converter Settings node"), "{message}");
}

#[test]
fn events() {
    passes("events", json!(null));
    passes("events", json!({}));
    passes("events", json!({"type": "model.delta", "ts": 1, "seq": 2}));
    let message = refusal("events", json!("model.delta"));
    assert!(message.contains("needs an event map"), "{message}");
    assert!(message.contains("wire an Agent's \"events\" output"), "{message}");
}

#[test]
fn gen_params() {
    passes("gen_params", json!(null));
    passes("gen_params", json!({}));
    passes("gen_params", json!({"temperature": 0.2, "max_tokens": 512}));
    let message = refusal("gen_params", json!(0.2));
    assert!(message.contains("needs generation parameters"), "{message}");
    assert!(message.contains("wire an Inference Settings node"), "{message}");
}

#[test]
fn pool_info() {
    passes("pool_info", json!(null));
    passes("pool_info", json!({}));
    passes("pool_info", json!({"pools": [{"id": "p1", "slots": 2}]}));
    let message = refusal("pool_info", json!(1));
    assert!(message.contains("needs a pool-status map"), "{message}");
    assert!(message.contains("read it from the runtime's status"), "{message}");
}

#[test]
fn silk_workspace() {
    passes("silk_workspace", json!(null));
    passes("silk_workspace", json!({}));
    passes(
        "silk_workspace",
        json!({"project": "/p", "folder": "/p-worktrees/shared", "branch": "feature/one", "shared": true}),
    );
    let message = refusal("silk_workspace", json!({"project": "/p", "folder": "/f", "branch": "b"}));
    assert!(message.contains("needs \"shared\": wire a Workspace node"), "{message}");
    let message = refusal("silk_workspace", json!({"project": "/p", "folder": "/f", "shared": true}));
    assert!(message.contains("needs \"branch\": wire a Workspace node"), "{message}");
}

#[test]
fn a_name_no_port_type_has_is_refused() {
    let error = kernel_validate("gguf_model", &json!({})).unwrap_err();
    assert_eq!(
        error,
        PortError::new("gguf_model", "is not a Silk port type; silk-wire registers 24 of them")
    );
    assert_eq!(error.to_string(), "gguf_model is not a Silk port type; silk-wire registers 24 of them");
}

#[test]
fn every_port_type_of_silk_wire_has_a_rule_here() {
    for port in silk_wire::ports::PORT_TYPES {
        passes(port.name, json!(null));
    }
}
