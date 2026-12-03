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
    // A loopback literal with another host's name glued to the `]`: the same
    // rebinding shape, one bracket away from passing.
    let rebinding = host.post_as("[::1]evil.com", "/v1/convert", "{}");
    assert_eq!(rebinding.status, 421, "{}", rebinding.body);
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

    // `dimensions` is a width: one the ladder cannot serve is refused before
    // anything loads (no silent truncation, no unpinnable space).
    let bad_dimensions = host.post("/v1/embeddings", r#"{"input": "hello", "dimensions": 16}"#);
    assert_eq!(bad_dimensions.status, 400, "{}", bad_dimensions.body);
    assert!(bad_dimensions.json()["error"].as_str().unwrap_or_default().contains("32..=768"));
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

#[test]
fn version_names_the_crate_and_the_embroider_it_was_built_against() {
    for flag in ["--version", "-V"] {
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_silk-onnx-serve"))
            .arg(flag)
            .output()
            .expect("cannot run the binary");
        assert_eq!(output.status.code(), Some(0), "{flag}");
        let stdout = String::from_utf8_lossy(&output.stdout);
        // The manager greps both halves before it spawns this host.
        assert_eq!(
            stdout.trim(),
            format!("silk-onnx-serve {} (embroider {})", env!("CARGO_PKG_VERSION"), "0.16.1"),
            "{flag}"
        );
    }
}

#[test]
fn the_env_token_guards_the_admin_routes_and_leaves_the_model_wire_open() {
    let host = Host::start_with(&["--device", "cpu", "--model", EMBED], &[("SILK_ONNX_TOKEN", "s3cret")]);
    let body = format!(r#"{{"model_id": "{EMBED}"}}"#);
    for path in ["/admin/load", "/admin/unload", "/admin/shutdown"] {
        let refused = host.post(path, &body);
        assert_eq!(refused.status, 401, "{path} without a token: {}", refused.body);
        let error = refused.json();
        assert_eq!(error["error"]["type"], "auth_required", "{path}: {error}");
        assert_eq!(error["error"]["message"], "valid bearer token required", "{path}: {error}");
    }
    // `/admin/unload` on a model nothing loaded answers 200: the token is the
    // only gate, and no weights are needed to say "not loaded".
    let allowed = host.post_with_token("/admin/unload", &body, "s3cret");
    assert_eq!(allowed.status, 200, "{}", allowed.body);
    assert_eq!(allowed.json()["unloaded"], false);

    // The model wire and `/health` never want the token: `okf serve` attaches
    // to a lane B `endpoint_url` without it.
    assert_eq!(host.get("/health").status, 200);
    assert_eq!(host.get("/v1/models").status, 200);
    assert_eq!(host.get("/health").json()["auth"], "bearer");
}

#[test]
fn a_token_on_stdin_guards_the_admin_routes() {
    let host = Host::start_with_stdin(&["--device", "cpu", "--token-stdin"], "from-stdin");
    let body = format!(r#"{{"model_id": "{EMBED}"}}"#);
    assert_eq!(host.post("/admin/unload", &body).status, 401);
    assert_eq!(host.post_with_token("/admin/unload", &body, "from-stdin").status, 200);
}

#[test]
fn an_empty_token_line_is_refused_before_serving() {
    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_silk-onnx-serve"))
        .args(["--token-stdin"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("cannot run the binary");
    {
        use std::io::Write;
        let mut stdin = child.stdin.take().expect("no stdin pipe");
        stdin.write_all(b"\n").expect("cannot write the empty line");
    }
    let output = child.wait_with_output().expect("the host did not exit");
    assert_eq!(output.status.code(), Some(2), "an empty token line is a bad argument");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("--token-stdin"), "{stderr}");
    assert!(String::from_utf8_lossy(&output.stdout).is_empty(), "nothing may be served: {output:?}");
}

#[test]
fn a_closed_stdin_is_a_bad_argument_not_a_host() {
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_silk-onnx-serve"))
        .arg("--token-stdin")
        .stdin(std::process::Stdio::null())
        .output()
        .expect("cannot run the binary");
    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("--token-stdin"), "{stderr}");
    assert!(String::from_utf8_lossy(&output.stdout).is_empty(), "nothing may be served");
}

#[test]
fn an_unknown_view_is_a_404_on_the_scoped_routes() {
    let host = Host::start(&["--device", "cpu", "--model", EMBED]);
    let models = host.get("/views/view-1/v1/models");
    assert_eq!(models.status, 404, "{}", models.body);
    assert!(models.json()["error"].as_str().unwrap_or_default().contains("no view"));
    let embeddings = host.post("/views/view-7/v1/embeddings", "{\"input\": \"hi\"}");
    assert_eq!(embeddings.status, 404, "{}", embeddings.body);
}

#[test]
fn admin_shutdown_stops_the_process_with_a_clean_exit() {
    let mut host = Host::start(&["--device", "cpu", "--model", EMBED]);
    let answer = host.post("/admin/shutdown", "{}");
    assert_eq!(answer.status, 200, "{}", answer.body);
    assert_eq!(answer.json(), serde_json::json!({"ok": true, "shutting_down": true}));
    let status =
        host.wait_exit(std::time::Duration::from_secs(30)).expect("/admin/shutdown must stop the host");
    assert_eq!(status.code(), Some(0), "a shutdown on request is a clean exit");
}
