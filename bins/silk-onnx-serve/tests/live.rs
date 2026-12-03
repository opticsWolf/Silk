//! Live route tests: real weights, real sessions, real conversions.
//!
//! `#[ignore]`d because they open ONNX sessions (the models must be in the
//! Hugging Face cache or downloadable). Run them once locally with:
//!
//! ```sh
//! export ORT_DYLIB_PATH='<venv>/Lib/site-packages/onnxruntime/capi/onnxruntime.dll'
//! HF_HUB_OFFLINE=1 cargo test -p silk-onnx-serve --test live -- --ignored --nocapture
//! ```
//!
//! `live_identity_matches_the_opened_session` is the important one for okfgraph
//! lane B: it pins that the identity this host publishes *before* a model loads
//! is byte-identical to the one it publishes from the opened session, which is
//! the row (and `space`) a graph pins.

mod harness;

use base64::Engine as _;
use harness::Host;

const EMBED: &str = "google/embeddinggemma-2";
const VISION: &str = "google/embeddinggemma-2-vision";
const RERANK: &str = "cross-encoder/ms-marco-MiniLM-L-6-v2";
const DECIDE: &str = "knowledgator/gliclass-small-v1.0";

/// A deterministic 16x16 RGB PNG, generated in the test (no fixture binary).
fn png_bytes() -> Vec<u8> {
    let mut image = image::RgbImage::new(16, 16);
    for (x, y, pixel) in image.enumerate_pixels_mut() {
        *pixel = image::Rgb([(x * 16) as u8, (y * 16) as u8, ((x + y) * 8) as u8]);
    }
    let mut bytes = std::io::Cursor::new(Vec::new());
    image.write_to(&mut bytes, image::ImageFormat::Png).expect("cannot encode the PNG");
    bytes.into_inner()
}

fn vectors(answer: &harness::Answer) -> Vec<Vec<f64>> {
    let body = answer.json();
    body["data"]
        .as_array()
        .expect("data[]")
        .iter()
        .map(|row| {
            row["embedding"]
                .as_array()
                .expect("embedding[]")
                .iter()
                .map(|x| x.as_f64().expect("number"))
                .collect()
        })
        .collect()
}

#[test]
#[ignore = "opens an ONNX session; needs the embeddinggemma-2 weights"]
fn embeds_tokenizes_and_pins_one_space() {
    let host = Host::start(&["--device", "cpu", "--model", EMBED, "--dim", "512"]);
    let before = host.get("/v1/models").json();
    let answer = host.post(
        "/v1/embeddings",
        r#"{"input": ["a quick brown fox", "a quick brown fox", "unrelated text"], "task": "query"}"#,
    );
    assert_eq!(answer.status, 200, "{}", answer.body);
    let body = answer.json();
    assert_eq!(body["object"], "list");
    assert_eq!(body["model"], EMBED);
    let rows = vectors(&answer);
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0].len(), 512);
    let norm: f64 = rows[0].iter().map(|x| x * x).sum::<f64>().sqrt();
    assert!((norm - 1.0).abs() < 1e-3, "not L2-normalised: {norm}");
    assert_eq!(rows[0], rows[1], "the same text must give the same vector");
    assert_ne!(rows[0], rows[2], "different texts must differ");
    assert!(body["usage"]["prompt_tokens"].as_u64().unwrap_or(0) > 0, "usage: {}", body["usage"]);

    let tokenize = host.post("/tokenize", r#"{"content": "a quick brown fox"}"#);
    assert_eq!(tokenize.status, 200, "{}", tokenize.body);
    let tokens = tokenize.json();
    assert!(tokens["count"].as_u64().unwrap_or(0) > 0, "{tokens}");
    assert_eq!(
        tokens["tokens"].as_array().map(Vec::len),
        tokens["count"].as_u64().map(|n| n as usize),
        "{tokens}"
    );

    // Identity is the same before and after the session opened.
    let after = host.get("/v1/models").json();
    assert_eq!(before, after, "identity must not move when a model loads");
    assert_eq!(after["data"][0]["precision"], "fp32");
    assert_eq!(after["data"][0]["dim"], 512);

    let health = host.get("/health").json();
    assert_eq!(health["loaded"][0], EMBED);
    assert_eq!(health["pins"][EMBED], after["data"][0]["space"]);
}

#[test]
#[ignore = "opens ONNX sessions; needs the embeddinggemma-2 weights"]
fn a_matryoshka_ladder_is_served_from_one_session() {
    let host = Host::start(&["--device", "cpu", "--model", EMBED]);
    let wide = host.post("/admin/load", &format!(r#"{{"model_id": "{EMBED}", "dim": 512}}"#)).json();
    let narrow = host.post("/admin/load", &format!(r#"{{"model_id": "{EMBED}", "dim": 256}}"#)).json();
    assert_eq!(wide["dim"], 512);
    assert_eq!(wide["engine_refcount"], 1);
    assert_eq!(narrow["engine_refcount"], 2, "one session serves both widths: {narrow}");
    assert_ne!(wide["space"], narrow["space"], "a width is a space: {wide} / {narrow}");

    // One warm session, two served handles.
    let health = host.get("/health").json();
    assert_eq!(health["loaded"], serde_json::json!([EMBED]));
    assert_eq!(health["views"].as_array().map(Vec::len), Some(2), "{health}");
    assert_eq!(health["views"][0]["space"], wide["space"]);

    for (loaded, dim) in [(&wide, 512), (&narrow, 256)] {
        let handle = loaded["handle_id"].as_str().expect("handle");
        let rows = host.get(&format!("/views/{handle}/v1/models")).json();
        assert_eq!(rows["data"][0]["dim"], dim, "the scoped row is the view's own: {rows}");
        assert_eq!(rows["data"][0]["space"], loaded["space"]);

        let answer =
            host.post(&format!("/views/{handle}/v1/embeddings"), r#"{"input": "a quick brown fox"}"#);
        assert_eq!(answer.status, 200, "{}", answer.body);
        let vectors = vectors(&answer);
        assert_eq!(vectors[0].len(), dim, "the scoped route answers its view's width");
        let norm: f64 = vectors[0].iter().map(|x| x * x).sum::<f64>().sqrt();
        assert!((norm - 1.0).abs() < 1e-3, "{handle} is not unit-norm: {norm}");
    }

    // Staged release: the 256 view goes, the session stays for the 512 one.
    let first = host
        .post("/admin/unload", &format!(r#"{{"handle_id": "{}"}}"#, narrow["handle_id"].as_str().unwrap()))
        .json();
    assert_eq!(first["unloaded"], true);
    assert_eq!(first["engine_dropped"], false, "{first}");
    let last = host
        .post("/admin/unload", &format!(r#"{{"handle_id": "{}"}}"#, wide["handle_id"].as_str().unwrap()))
        .json();
    assert_eq!(last["engine_dropped"], true, "{last}");
    assert_eq!(host.get("/health").json()["loaded"].as_array().map(Vec::len), Some(0));
}

#[test]
#[ignore = "opens an ONNX session; needs the ms-marco reranker weights"]
fn reranks_with_top_n() {
    let host = Host::start(&["--device", "cpu", "--model", RERANK]);
    let answer = host.post(
        "/v1/rerank",
        r#"{"query": "what is the capital of France?",
            "documents": ["Paris is the capital of France.", "Bananas are yellow.",
                          {"text": "Berlin is in Germany."}],
            "top_n": 2}"#,
    );
    assert_eq!(answer.status, 200, "{}", answer.body);
    let body = answer.json();
    assert_eq!(body["model"], RERANK);
    let results = body["results"].as_array().expect("results[]");
    assert_eq!(results.len(), 2, "top_n truncates: {body}");
    assert_eq!(results[0]["index"], 0, "the relevant document leads: {body}");
    let first = results[0]["relevance_score"].as_f64().expect("score");
    let second = results[1]["relevance_score"].as_f64().expect("score");
    assert!(first >= second, "results are best first: {body}");
    assert!(body["usage"]["prompt_tokens"].as_u64().unwrap_or(0) > 0);
}

#[test]
#[ignore = "opens ONNX sessions; needs the embeddinggemma-2 (text + vision) weights"]
fn image_embeddings_land_in_the_partner_space() {
    let host = Host::start(&["--device", "cpu", "--model", VISION, "--model", EMBED, "--dim", "512"]);
    let encoded = base64::engine::general_purpose::STANDARD.encode(png_bytes());
    let answer =
        host.post("/v1/images/embeddings", &format!(r#"{{"model": "{VISION}", "image": ["{encoded}"]}}"#));
    assert_eq!(answer.status, 200, "{}", answer.body);
    let rows = vectors(&answer);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].len(), 512);
    let norm: f64 = rows[0].iter().map(|x| x * x).sum::<f64>().sqrt();
    assert!((norm - 1.0).abs() < 1e-2, "not L2-normalised: {norm}");

    let identity = host.get("/v1/models?kind=vision").json();
    assert_eq!(identity["data"][0]["text_partner"], EMBED);
    assert!(identity["data"][0]["text_partner_space"]
        .as_str()
        .unwrap_or_default()
        .starts_with("embroider/google/embeddinggemma-2@"));
}

#[test]
#[ignore = "opens an ONNX session; needs the GLiClass decider weights"]
fn systemone_answers_choice_and_score_questions() {
    let host = Host::start(&["--device", "cpu", "--model", DECIDE]);
    let answer = host.post(
        "/v1/systemone",
        r#"{"state": "I was charged twice for the same order.",
            "questions": {
              "route": {"type": "choice", "instructions": "Which queue handles this?",
                        "criteria": {"billing": "payments and invoices", "shipping": null}},
              "urgency": {"type": "score", "instructions": "How urgent is this?",
                          "criteria": ["can wait", "this week", "today"]}}}"#,
    );
    assert_eq!(answer.status, 200, "{}", answer.body);
    let body = answer.json();
    let route = &body["answers"]["route"];
    assert_eq!(route["type"], "choice");
    let choice = route["choice"].as_str().unwrap_or_default();
    assert!(choice == "billing" || choice == "shipping", "choice: {choice}");
    assert!(route["confidence"].as_f64().unwrap_or(0.0) > 0.0);
    let urgency = &body["answers"]["urgency"];
    assert_eq!(urgency["type"], "score");
    let score = urgency["score"].as_f64().expect("score");
    assert!((0.0..=2.0).contains(&score), "score: {score}");
    assert_eq!(urgency["legend"]["1"], "this week");
    assert!(body["usage"]["input_tokens"].as_u64().unwrap_or(0) > 0);

    // GLiClass has no noul head: llama.cpp answers 501 there, so does this.
    let noul = host.post(
        "/v1/systemone",
        r#"{"state": "I am furious.", "questions": {"angry": {"type": "noul", "instructions": "Angry?"}}}"#,
    );
    assert_eq!(noul.status, 501, "{}", noul.body);
}

#[test]
#[ignore = "opens an ONNX session; needs the Laya typed-decisions checkpoint"]
fn systemone_answers_noul_questions_on_laya() {
    // GLiClass has no noul head; the marker-layout (Laya) and slot-layout
    // (decider-2b) checkpoints do, and answer `{type: noul, noul}`.
    let host = Host::start(&["--device", "cpu", "--model", "convaiinnovations/laya-typed-decisions"]);
    let answer = host.post(
        "/v1/systemone",
        r#"{"state": "I was charged twice for the same order and nobody answers.",
            "questions": {
              "billing": {"type": "noul", "instructions": "Is this a billing problem?"},
              "route": {"type": "choice", "instructions": "Which queue handles this?",
                        "criteria": {"billing": "payments and invoices", "shipping": null}},
              "urgency": {"type": "score", "instructions": "How urgent is this?",
                          "criteria": ["can wait", "this week", "today"]}}}"#,
    );
    assert_eq!(answer.status, 200, "{}", answer.body);
    let body = answer.json();
    let noul = body["answers"]["billing"]["noul"].as_f64().expect("noul");
    assert!((0.0..=1.0).contains(&noul), "noul: {noul}");
    assert_eq!(body["answers"]["route"]["type"], "choice");
    assert_eq!(body["answers"]["urgency"]["type"], "score");
    assert_eq!(body["model"], "convaiinnovations/laya-typed-decisions");
}

#[test]
#[ignore = "runs the converter (Office path needs no weights, PDF text layer either)"]
fn converts_office_and_pdf_to_markdown() {
    let host = Host::start(&["--device", "cpu"]);
    let output = tempfile::tempdir().expect("tempdir");

    for (name, settings) in [
        ("sample.docx", r#"{"routing_mode": "never"}"#),
        // The fast PDF path: text layer only, no ONNX models.
        ("tiny.pdf", r#"{"routing_mode": "never"}"#),
    ] {
        let path = harness::fixture(name);
        assert!(path.is_file(), "missing fixture {}", path.display());
        let request = format!(
            r#"{{"path": "{}", "output_dir": "{}", "settings": {}}}"#,
            path.display().to_string().replace('\\', "\\\\"),
            output.path().display().to_string().replace('\\', "\\\\"),
            settings
        );
        let answer = host.post("/v1/convert", &request);
        assert_eq!(answer.status, 200, "{}: {}", name, answer.body);
        let lines: Vec<&str> = answer.body.lines().filter(|line| !line.trim().is_empty()).collect();
        assert!(!lines.is_empty(), "{name}: no NDJSON lines");
        let last: serde_json::Value =
            serde_json::from_str(lines.last().expect("last line")).expect("last line is JSON");
        assert!(last.get("error").is_none(), "{name}: {last}");
        assert_eq!(last["document"], true, "{name}: {last}");
        let md = last["md_path"].as_str().expect("md_path");
        assert!(std::path::Path::new(md).is_file(), "{name}: no {md}");
    }
}

#[test]
#[ignore = "opens an ONNX session; needs the embeddinggemma-2 weights"]
fn idle_unloads_a_warm_model() {
    let host = Host::start(&["--device", "cpu", "--model", EMBED, "--dim", "512", "--idle", "1"]);
    let answer = host.post("/v1/embeddings", r#"{"input": "hello"}"#);
    assert_eq!(answer.status, 200, "{}", answer.body);
    assert_eq!(host.get("/health").json()["loaded"][0], EMBED);
    std::thread::sleep(std::time::Duration::from_secs(4));
    let health = host.get("/health").json();
    assert_eq!(
        health["loaded"].as_array().map(Vec::len),
        Some(0),
        "the idle sweep must unload the model: {health}"
    );
}
