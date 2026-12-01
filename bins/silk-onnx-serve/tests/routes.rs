//! Offline route tests: start the real process on port 0 and speak HTTP.
//!
//! These open no ONNX session — every case stops before the first inference
//! (identity is answered from the registry, refusals happen before a model
//! loads) — so they run on any machine. The tests that need weights are in
//! `live.rs` and are `#[ignore]`d.

mod harness;

use harness::Host;

const EMBED: &str = "google/embeddinggemma-2";
const VISION: &str = "google/embeddinggemma-2-vision";
const RERANK: &str = "cross-encoder/ms-marco-MiniLM-L-6-v2";
const DECIDE: &str = "knowledgator/gliclass-small-v1.0";

#[test]
fn announces_one_json_line_with_url_and_pid() {
    let host = Host::start(&["--listen", "127.0.0.1:0", "--device", "cpu", "--model", EMBED]);
    assert!(host.url.starts_with("http://127.0.0.1:"), "url: {}", host.url);
    assert!(host.url.ends_with(|c: char| c.is_ascii_digit()), "url: {}", host.url);
    assert_ne!(host.pid, 0);
    assert!(host.extra_stdout().is_empty(), "nothing else may land on stdout: {:?}", host.extra_stdout());
}

#[test]
fn a_non_loopback_host_is_refused_with_421() {
    let host = Host::start(&["--device", "cpu", "--model", EMBED]);
    // A page that rebinds its own name to 127.0.0.1 sends its name as Host.
    let answer = host.post_as("attacker.example:8080", "/v1/convert", r#"{"path": "x", "output_dir": "y"}"#);
    assert_eq!(answer.status, 421, "{}", answer.body);
    for name in ["localhost:1", "127.0.0.1", "[::1]:9", "LOCALHOST."] {
        let answer = host.post_as(name, "/v1/convert", "{}");
        assert_ne!(answer.status, 421, "{name} is loopback: {}", answer.body);
    }
}

#[test]
fn health_reports_engine_providers_and_no_models_loaded() {
    let host = Host::start(&["--device", "cpu", "--model", EMBED]);
    let answer = host.get("/health");
    assert_eq!(answer.status, 200, "{}", answer.body);
    let health = answer.json();
    assert_eq!(health["ok"], true);
    assert_eq!(health["status"], "ok");
    assert_eq!(health["engine"], "embroider");
    assert_eq!(health["engine_version"], "0.16.1");
    assert_eq!(health["device"], "cpu");
    assert_eq!(health["providers"][0], "cpu");
    assert_eq!(health["loaded"].as_array().map(Vec::len), Some(0));
    assert!(health.get("runtime").is_some(), "{}", health);
}

#[test]
fn health_marks_a_loopback_bind_as_not_exposed() {
    let host = Host::start(&["--device", "cpu", "--model", EMBED]);
    let answer = host.get("/health");
    assert_eq!(answer.status, 200, "{}", answer.body);
    let health = answer.json();
    assert_eq!(health["exposed"], false, "a loopback bind is not exposed: {health}");
    assert!(health["warning"].is_null(), "no warning on a loopback bind: {health}");
}

#[test]
fn models_publishes_the_embeddinggemma_identity_okfgraph_pins() {
    let host = Host::start(&["--device", "cpu", "--model", EMBED, "--dim", "512"]);
    let answer = host.get("/v1/models");
    assert_eq!(answer.status, 200, "{}", answer.body);
    let body = answer.json();
    assert_eq!(body["object"], "list");
    let rows = body["data"].as_array().expect("data[]");
    assert_eq!(rows.len(), 1, "{body}");
    let row = &rows[0];
    assert_eq!(row["id"], EMBED);
    assert_eq!(row["object"], "model");
    assert_eq!(row["kind"], "embed");
    assert_eq!(row["engine"], "embroider");
    assert_eq!(row["contract"], "0.15");
    assert_eq!(row["device"], "cpu");
    assert_eq!(row["precision"], "fp32");
    assert_eq!(row["dim"], 512);
    assert_eq!(row["native_dim"], 768);
    assert_eq!(row["max_length"], 8192);
    assert_eq!(row["ladder"], serde_json::json!([128, 256, 512, 768]));
    assert_eq!(row["family"], "embeddinggemma-2");
    assert_eq!(row["tuning"], "text_embed");
    let revision = row["revision"].as_str().unwrap_or_default();
    assert!(!revision.is_empty() && revision != "?", "revision: {revision}");
    let space = row["space"].as_str().unwrap_or_default();
    assert!(space.starts_with(&format!("embroider/{EMBED}@")), "space: {space}");
    assert!(space.ends_with(":fp32:512:8192:text_embed:v1"), "space: {space}");
    assert!(space.contains(&format!("@{revision}:")), "space: {space}");

    // The alias route answers the same list, and the filters narrow it.
    assert_eq!(host.get("/models").status, 200);
    let vision_only = host.get("/v1/models?kind=vision").json();
    assert_eq!(vision_only["data"].as_array().map(Vec::len), Some(0));
    let by_name = host.get(&format!("/v1/models?model={EMBED}")).json();
    assert_eq!(by_name["data"].as_array().map(Vec::len), Some(1));
}

#[test]
fn vision_identity_names_its_text_partner_space() {
    let host = Host::start(&["--device", "cpu", "--model", VISION, "--model", EMBED, "--dim", "512"]);
    let body = host.get("/v1/models?kind=vision").json();
    let rows = body["data"].as_array().expect("data[]");
    assert_eq!(rows.len(), 1, "{body}");
    let row = &rows[0];
    assert_eq!(row["kind"], "vision");
    assert_eq!(row["text_partner"], EMBED);
    assert_eq!(row["max_length"], 0);
    assert_eq!(row["tuning"], "vision");
    let partner_space = row["text_partner_space"].as_str().unwrap_or_default();
    assert!(partner_space.starts_with(&format!("embroider/{EMBED}@")), "partner space: {partner_space}");
    assert!(row["space"].as_str().unwrap_or_default().ends_with(":0:vision:v1"), "space: {}", row["space"]);
}

#[test]
fn unknown_route_is_404_and_bad_bodies_are_400() {
    let host = Host::start(&["--device", "cpu", "--model", EMBED]);
    let missing = host.get("/nope");
    assert_eq!(missing.status, 404, "{}", missing.body);
    assert!(missing.json()["error"].is_string());

    let not_object = host.post("/v1/embeddings", "[]");
    assert_eq!(not_object.status, 400, "{}", not_object.body);

    let bad_json = host.post("/v1/embeddings", "{not json");
    assert_eq!(bad_json.status, 400, "{}", bad_json.body);

    let bad_input = host.post("/v1/embeddings", r#"{"input": 5}"#);
    assert_eq!(bad_input.status, 400, "{}", bad_input.body);
    assert!(bad_input.json()["error"].as_str().unwrap_or_default().contains("input must be"));

    // `dimensions` is refused before anything loads: no silent truncation.
    let bad_dimensions = host.post("/v1/embeddings", r#"{"input": "hello", "dimensions": 128}"#);
    assert_eq!(bad_dimensions.status, 400, "{}", bad_dimensions.body);
    assert!(bad_dimensions.json()["error"].as_str().unwrap_or_default().contains("this host serves"));
}

#[test]
fn kind_mismatches_are_501() {
    let host = Host::start(&["--device", "cpu", "--model", RERANK, "--model", VISION]);
    let embeddings = host.post("/v1/embeddings", &format!(r#"{{"model": "{RERANK}", "input": "hello"}}"#));
    assert_eq!(embeddings.status, 501, "{}", embeddings.body);
    assert!(embeddings.json()["error"].as_str().unwrap_or_default().contains("rerank"));

    // A vision slot has no text tokenizer.
    let tokenize = host.post("/tokenize", &format!(r#"{{"model": "{VISION}"}}"#));
    assert_eq!(tokenize.status, 501, "{}", tokenize.body);
}

#[test]
fn unknown_model_and_missing_model_are_400() {
    let host = Host::start(&["--device", "cpu"]);
    let none = host.post("/v1/embeddings", r#"{"input": "hello"}"#);
    assert_eq!(none.status, 400, "{}", none.body);
    assert!(none.json()["error"].as_str().unwrap_or_default().contains("no model named"));

    let unknown = host.post("/v1/embeddings", r#"{"model": "nobody/nothing", "input": "hello"}"#);
    assert_eq!(unknown.status, 400, "{}", unknown.body);
    assert!(unknown.json()["error"].as_str().unwrap_or_default().contains("registry"));
}

#[test]
fn rerank_and_systemone_validate_before_loading() {
    let host = Host::start(&["--device", "cpu", "--model", RERANK, "--model", DECIDE]);
    let documents = host.post("/v1/rerank", r#"{"query": "q", "documents": 5}"#);
    assert_eq!(documents.status, 400, "{}", documents.body);

    let images = host.post("/v1/images/embeddings", r#"{"image": "not base64!"}"#);
    assert_eq!(images.status, 400, "{}", images.body);

    let no_questions = host.post("/v1/systemone", r#"{"state": "text"}"#);
    assert_eq!(no_questions.status, 400, "{}", no_questions.body);

    let bad_type = host.post(
        "/v1/systemone",
        r#"{"state": "text", "questions": {"q": {"type": "rank", "instructions": "x"}}}"#,
    );
    assert_eq!(bad_type.status, 400, "{}", bad_type.body);
    assert!(bad_type.json()["error"].as_str().unwrap_or_default().contains("unknown type"));

    let empty_state = host
        .post("/v1/systemone", r#"{"state": "", "questions": {"q": {"type": "noul", "instructions": "x"}}}"#);
    assert_eq!(empty_state.status, 400, "{}", empty_state.body);
}

#[test]
fn convert_requires_path_and_output_dir() {
    let host = Host::start(&["--device", "cpu"]);
    let missing = host.post("/v1/convert", r#"{"path": "in.pdf"}"#);
    assert_eq!(missing.status, 400, "{}", missing.body);
    assert!(missing.json()["error"].as_str().unwrap_or_default().contains("output_dir"));
}

#[test]
fn admin_load_rejects_unknown_ids_and_unload_is_idempotent() {
    let host = Host::start(&["--device", "cpu"]);
    let unknown = host.post("/admin/load", r#"{"model": "nobody/nothing"}"#);
    assert_eq!(unknown.status, 400, "{}", unknown.body);

    let nothing = host.post("/admin/unload", &format!(r#"{{"model": "{EMBED}"}}"#));
    assert_eq!(nothing.status, 200, "{}", nothing.body);
    assert_eq!(nothing.json()["unloaded"], false);
}

#[test]
fn bad_arguments_exit_2() {
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_silk-onnx-serve"))
        .args(["--model", "nobody/nothing"])
        .output()
        .expect("cannot run the binary");
    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("not in embroider's registry"), "{stderr}");
}
