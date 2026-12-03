// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! What the four document kinds share (§15.1 rows 37–40, Python's
//! `functions/bobine_convert.py`).
//!
//! **Converter Settings** puts bobine's options on a `bobine_settings` wire; the
//! three converters read that wire and turn a file — or a folder of them — into
//! Markdown. The options, the words they are spelled with, the file types bobine
//! reads and the planning a conversion does before it runs are all here once,
//! because four kinds that each spelled `route  auto, device cuda` their own way
//! would drift by the second release.
//!
//! ## Where a conversion actually runs
//!
//! In `silk-onnx-serve`, not here and not in Weave's process: `import bobine`
//! loads an ONNX Runtime, and a second one beside the host's takes the process
//! down (§11.2 — the same reason the ONNX Loader describes a model instead of
//! loading it). `silk-runtime`'s `OnnxConverterLease` names the host's
//! `/v1/convert`, and `ensure_converter` is a public call a kernel can make
//! through [`crate::kernel::SilkCx::wait`] — but the conversion itself is a `POST` no crate in
//! this workspace can make yet, so a kernel plans the work and names the call it
//! lacks ([`CONVERT_MISSING`]); it never shells out to a worker.
//!
//! The *settings* themselves are plain data, so `silk.converter_settings` ports
//! completely: a graph can be built, saved and diffed with the right settings
//! whether or not a converter host is up.

use std::path::{Path, PathBuf};

use serde_json::{json, Map, Value};

use crate::kernel::{NodeError, PortValues};
use crate::ports::truthy;

use super::controls;
use super::file_path;

/// The routes a PDF page may take, cheapest first.
pub const ROUTES: &[&str] = &["never", "surgical", "auto", "always"];
/// The stack vocabulary for devices (the same words as the ONNX Loader).
pub const DEVICES: &[&str] = &["auto", "cpu", "cuda"];
/// The stack vocabulary for precisions.
pub const PRECISIONS: &[&str] = &["auto", "fp32", "fp16", "int8"];
/// The table backends bobine offers.
pub const TABLE_BACKENDS: &[&str] = &["slanet", "potatr", "auto"];
/// How figures are written beside the Markdown.
pub const IMAGE_MODES: &[&str] = &["link", "embed"];

/// The file types bobine reads (lower case, no dot).
pub const SUFFIXES: &[&str] = &[
    "pdf", "docx", "doc", "xlsx", "xlsm", "xls", "xlsb", "ods", "pptx", "ppt", "xml", "nxml", "txt", "md",
    "markdown", "rst", "html", "htm", "csv", "json",
];

/// The workbooks bobine reads.
pub const EXCEL_SUFFIXES: &[&str] = &["xlsx", "xlsm", "xls", "xlsb", "ods"];

/// The articles a JATS conversion reads.
pub const JATS_SUFFIXES: &[&str] = &["xml", "nxml"];

/// The remedy a person needs when no converter host is up.
pub const INSTALL_HINT: &str = "pip install bobine (Silk's `documents` extra)";

/// The status a converter shows when nothing is picked.
pub const PICK_A_FILE: &str = "Pick a file.";

/// What a converter reports: the conversion needs a *call* that does not exist.
///
/// Not "it is async": `OnnxSidecarManager::ensure_converter` is a public call
/// and [`crate::kernel::SilkCx::wait`] can make it. What is missing is the conversion itself —
/// a `POST /v1/convert` client — and naming the wrong absence would send the
/// next reader looking for a bridge that is already there.
pub const CONVERT_MISSING: &str =
    "converting needs a `POST /v1/convert` to silk-onnx-serve's host, and Silk has no client for \
     that call yet (`OnnxSidecarManager::ensure_converter` leases the host and stops there); a \
     kernel cannot make it";

/// What the Check button reports: there is no call that lists bobine's cache.
pub const CHECK_MISSING: &str =
    "listing bobine's model cache needs a cache-listing call from silk-onnx-serve, and Silk has \
     none yet (`OnnxSidecarManager` leases the host, it does not list the cache); a kernel cannot \
     make it";

/// bobine's options, as a graph stores them.
///
/// Every key is here whether or not a caller named it, because the wire is what
/// the converter reads: a missing key would be a `KeyError` there, and `describe`
/// would have nothing to count.
pub fn default_settings() -> Value {
    json!({
        "routing": "auto",
        "device": "auto",
        "precision": "auto",
        "table_backend": "slanet",
        "extract_images": true,
        "image_mode": "link",
        "detect_headings": true,
        "ocr_lang": "en",
        "formula_dpi": 200,
        "render_dpi": 300,
        "cache_dir": "",
    })
}

/// *settings* over the defaults, each key checked and junk keys dropped.
///
/// Python's `clean_settings`, including its two pre-0.9 rules, because a saved
/// graph may still speak them: `gpu` became `cuda`, and the separate
/// quantization row became `precision: int8` (only when precision was still
/// `fp32`, and never on a GPU save, where the old worker ignored int8 and ran
/// fp32 weights).
pub fn clean_settings(settings: Option<&Value>) -> Value {
    let mut out = default_settings();
    let Some(given) = settings.and_then(Value::as_object) else {
        return out;
    };
    for (key, choices) in [
        ("routing", ROUTES),
        ("device", DEVICES),
        ("precision", PRECISIONS),
        ("table_backend", TABLE_BACKENDS),
        ("image_mode", IMAGE_MODES),
    ] {
        let value = given.get(key).and_then(Value::as_str).unwrap_or("").trim().to_lowercase();
        if choices.contains(&value.as_str()) {
            out[key] = Value::String(value);
        }
    }
    for key in ["extract_images", "detect_headings"] {
        if let Some(value) = given.get(key) {
            out[key] = Value::Bool(truthy(value));
        }
    }
    for key in ["formula_dpi", "render_dpi"] {
        if let Some(value) = given.get(key) {
            let default = out[key].as_i64().unwrap_or(0);
            if let Some(number) = as_int(value) {
                out[key] = json!(number.clamp(72, 600));
            } else {
                out[key] = json!(default);
            }
        }
    }
    if let Some(lang) = given.get("ocr_lang").and_then(Value::as_str).map(str::trim) {
        if !lang.is_empty() {
            out["ocr_lang"] = Value::String(lang.to_string());
        }
    }
    let old_gpu = given.get("device").and_then(Value::as_str).unwrap_or("").trim().to_lowercase() == "gpu";
    if old_gpu {
        out["device"] = json!("cuda");
    } else {
        let precision = given.get("precision").and_then(Value::as_str).unwrap_or("").trim().to_lowercase();
        let quantization =
            given.get("quantization").and_then(Value::as_str).unwrap_or("").trim().to_lowercase();
        if matches!(precision.as_str(), "" | "fp32") && quantization == "int8" {
            out["precision"] = json!("int8");
        }
    }
    out["cache_dir"] = json!(given.get("cache_dir").and_then(Value::as_str).unwrap_or("").trim());
    out
}

/// The settings rows a node holds, read as the wire they make.
///
/// Python built the dict from the keys the node knows (`{k: inputs.get(k) for k
/// in DEFAULT_SETTINGS if k in inputs}`) and cleaned it; an unwired row is not in
/// the dict at all, so the default stands.
pub fn settings_from(inputs: &PortValues) -> Value {
    let mut given = Map::new();
    let defaults = default_settings();
    let Some(defaults) = defaults.as_object() else {
        return Value::Object(given);
    };
    for key in defaults.keys() {
        if let Some(value) = inputs.get(key) {
            given.insert(key.clone(), value.clone());
        }
    }
    clean_settings(Some(&Value::Object(given)))
}

/// One line for a status label, in the shared words (Python's `describe`).
pub fn describe(settings: &Value) -> String {
    let settings = clean_settings(Some(settings));
    let field = |key: &str| settings[key].as_str().unwrap_or("").to_string();
    if field("routing") == "never" {
        return format!("route never, tables {}", field("table_backend"));
    }
    let mut line = format!(
        "route {}, device {}, precision {}, tables {}",
        field("routing"),
        field("device"),
        field("precision"),
        field("table_backend")
    );
    if field("device") == "cuda" && field("precision") == "int8" {
        line.push_str(
            " (int8 formula weights decode differently on CUDA: bobine advises fp32 or fp16 there)",
        );
    }
    line
}

/// A JSON value as an integer, the way Python's `int()` read it.
fn as_int(value: &Value) -> Option<i64> {
    match value {
        Value::Number(number) => number.as_i64().or_else(|| number.as_f64().map(|value| value as i64)),
        Value::String(text) => text.trim().parse().ok(),
        Value::Bool(value) => Some(i64::from(*value)),
        _ => None,
    }
}

/// The files under *folder* bobine reads, sorted (Python's `files_in`).
pub fn files_in(folder: &Path, recursive: bool) -> Vec<PathBuf> {
    let mut found = Vec::new();
    collect(folder, recursive, &mut found);
    found.sort();
    found
}

/// Walk *folder*, appending every file whose extension bobine reads.
fn collect(folder: &Path, recursive: bool, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(folder) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            if recursive {
                collect(&path, recursive, out);
            }
            continue;
        }
        if path.is_file() && file_path::has_suffix(&path, SUFFIXES) {
            out.push(path);
        }
    }
}

/// A document converter's files and their folder (Python's `plan`).
///
/// A folder wins over a file, because that is what the node's own tooltip says
/// and because a folder is the setting a person means when they set both.
pub fn plan_document(inputs: &PortValues) -> Result<(Vec<PathBuf>, PathBuf), NodeError> {
    let folder = inputs.text("folder")?;
    let source = inputs.text("source")?;
    let (files, base) = if !folder.is_empty() {
        let root = file_path::expand_home(&folder);
        if !root.is_dir() {
            return Err(NodeError::new(format!("No folder at {folder}.")));
        }
        // A checkbox with a default is `controls::flag`'s question, and Python
        // asked it the same way: `inputs.get("recursive", False)`.
        let recursive = controls::flag(inputs, "recursive", false)?;
        let files = files_in(&root, recursive);
        if files.is_empty() {
            return Err(NodeError::new(format!("No document bobine reads in {folder}.")));
        }
        (files, root)
    } else if !source.is_empty() {
        let path = file_path::expand_home(&source);
        if !path.is_file() {
            return Err(NodeError::new(format!("No file at {source}.")));
        }
        let base = path.parent().map(Path::to_path_buf).unwrap_or_else(|| PathBuf::from("."));
        (vec![path], base)
    } else {
        return Err(NodeError::new("Pick a file or a folder to convert."));
    };
    let out = inputs.text("out_dir")?;
    let out = if out.is_empty() { base.join("markdown") } else { file_path::expand_home(&out) };
    Ok((files, out))
}

/// A single-file converter's source, with the suffix it must have
/// (Python's `_SingleFileNode._source_path`).
///
/// `Ok(None)` is "nothing picked yet": the node shows its hint and emits nothing,
/// which is a state of the form rather than a failure.
pub fn source_path(inputs: &PortValues, suffixes: &[&str]) -> Result<Option<PathBuf>, NodeError> {
    let raw = inputs.text("source")?;
    if raw.is_empty() {
        return Ok(None);
    }
    let path = file_path::expand_home(&raw);
    if !path.is_file() {
        return Err(NodeError::new(format!("No file at {raw}.")));
    }
    if !file_path::has_suffix(&path, suffixes) {
        let mut expected: Vec<String> = suffixes.iter().map(|suffix| format!(".{suffix}")).collect();
        expected.sort();
        return Err(NodeError::new(format!(
            "{}: expected {}.",
            file_path::file_name(&path),
            expected.join(", ")
        )));
    }
    Ok(Some(path))
}

/// Where a JATS conversion writes: `<out_dir>/…`, or `markdown` beside the file.
pub fn output_dir(inputs: &PortValues, source: &Path) -> Result<PathBuf, NodeError> {
    let out = inputs.text("out_dir")?;
    if !out.is_empty() {
        return Ok(file_path::expand_home(&out));
    }
    Ok(source.parent().map(Path::to_path_buf).unwrap_or_else(|| PathBuf::from(".")).join("markdown"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_defaults_are_the_rows_a_fresh_node_shows() {
        let settings = clean_settings(None);
        assert_eq!(settings["routing"], "auto");
        assert_eq!(settings["device"], "auto");
        assert_eq!(settings["precision"], "auto");
        assert_eq!(settings["table_backend"], "slanet");
        assert_eq!(settings["image_mode"], "link");
        assert_eq!(settings["extract_images"], true);
        assert_eq!(settings["detect_headings"], true);
        assert_eq!(settings["ocr_lang"], "en");
        assert_eq!(settings["formula_dpi"], 200);
        assert_eq!(settings["render_dpi"], 300);
        assert_eq!(settings["cache_dir"], "");
    }

    #[test]
    fn a_row_no_route_offers_falls_back_and_junk_keys_are_dropped() {
        let settings = clean_settings(Some(&json!({
            "routing": "sometimes", "device": "GPU", "table_backend": "magic",
            "nonsense": 1, "extract_images": 0,
        })));
        assert_eq!(settings["routing"], "auto", "an unknown route keeps the default");
        assert_eq!(settings["device"], "cuda", "the pre-0.9 gpu row");
        assert_eq!(settings["table_backend"], "slanet");
        assert_eq!(settings["extract_images"], false);
        assert!(settings.get("nonsense").is_none());
    }

    #[test]
    fn the_pre_09_quantization_row_becomes_int8_unless_the_device_was_a_gpu() {
        let settings = clean_settings(Some(&json!({"precision": "fp32", "quantization": "int8"})));
        assert_eq!(settings["precision"], "int8");
        let settings = clean_settings(Some(&json!({"precision": "fp16", "quantization": "int8"})));
        assert_eq!(settings["precision"], "fp16", "an explicit precision wins");
        let settings = clean_settings(Some(&json!({"device": "gpu", "quantization": "int8"})));
        assert_eq!(settings["precision"], "auto", "a gpu save keeps fp32 weights");
    }

    #[test]
    fn the_dpi_rows_are_clamped_and_a_language_is_kept_verbatim() {
        let settings = clean_settings(Some(&json!({
            "formula_dpi": 5, "render_dpi": "900", "ocr_lang": " de ",
        })));
        assert_eq!(settings["formula_dpi"], 72, "the low bound");
        assert_eq!(settings["render_dpi"], 600, "the high bound, from text");
        assert_eq!(settings["ocr_lang"], "de");
        let settings = clean_settings(Some(&json!({"formula_dpi": "wide"})));
        assert_eq!(settings["formula_dpi"], 200, "unreadable keeps the default");
    }

    #[test]
    fn the_settings_wire_is_the_rows_that_are_wired_over_the_defaults() {
        let inputs = PortValues::new().with("routing", "never").with("render_dpi", 150);
        let settings = settings_from(&inputs);
        assert_eq!(settings["routing"], "never");
        assert_eq!(settings["render_dpi"], 150);
        assert_eq!(settings["formula_dpi"], 200);
        assert_eq!(settings["cache_dir"], "");
    }

    #[test]
    fn the_description_says_the_stack_words_and_warns_about_int8_on_cuda() {
        assert_eq!(
            describe(&json!({"routing": "auto", "device": "cuda", "precision": "fp16"})),
            "route auto, device cuda, precision fp16, tables slanet"
        );
        assert_eq!(describe(&json!({"routing": "never"})), "route never, tables slanet");
        assert!(describe(&json!({"device": "cuda", "precision": "int8"})).ends_with(
            "(int8 formula weights decode differently on CUDA: bobine advises fp32 or fp16 there)"
        ));
    }

    #[test]
    fn a_folder_of_documents_is_planned_with_its_output_folder() {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("paper.pdf"), b"").unwrap();
        std::fs::write(root.path().join("notes.md"), b"").unwrap();
        std::fs::write(root.path().join("image.png"), b"").unwrap();
        let nested = root.path().join("more");
        std::fs::create_dir_all(&nested).unwrap();
        std::fs::write(nested.join("chapter.txt"), b"").unwrap();
        let folder = root.path().display().to_string();

        let inputs = PortValues::new().with("folder", folder.clone());
        let (files, out) = plan_document(&inputs).expect("a folder of documents");
        assert_eq!(files.len(), 2, "png is not one bobine reads: {files:?}");
        assert_eq!(out, root.path().join("markdown"));

        let recursive = inputs.with("recursive", true);
        let (files, _out) = plan_document(&recursive).expect("including subfolders");
        assert_eq!(files.len(), 3);
    }

    #[test]
    fn a_conversion_plan_is_pythons_four_refusals() {
        let nowhere = PortValues::new().with("folder", "/nowhere/at/all");
        assert_eq!(plan_document(&nowhere).unwrap_err().message, "No folder at /nowhere/at/all.");
        let empty = tempfile::tempdir().unwrap();
        let folder = empty.path().display().to_string();
        assert_eq!(
            plan_document(&PortValues::new().with("folder", folder.clone())).unwrap_err().message,
            format!("No document bobine reads in {folder}.")
        );
        assert_eq!(
            plan_document(&PortValues::new().with("source", "/nowhere/paper.pdf")).unwrap_err().message,
            "No file at /nowhere/paper.pdf."
        );
        assert_eq!(
            plan_document(&PortValues::new()).unwrap_err().message,
            "Pick a file or a folder to convert."
        );
    }

    #[test]
    fn a_single_file_converter_names_the_suffixes_it_reads() {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("article.xml"), b"").unwrap();
        std::fs::write(root.path().join("book.docx"), b"").unwrap();
        let good = PortValues::new().with("source", root.path().join("article.xml").display().to_string());
        assert!(source_path(&good, JATS_SUFFIXES).unwrap().is_some());
        assert_eq!(source_path(&PortValues::new(), JATS_SUFFIXES).unwrap(), None);
        let wrong = PortValues::new().with("source", root.path().join("book.docx").display().to_string());
        assert_eq!(
            source_path(&wrong, JATS_SUFFIXES).unwrap_err().message,
            "book.docx: expected .nxml, .xml."
        );
        assert_eq!(
            source_path(&wrong, EXCEL_SUFFIXES).unwrap_err().message,
            "book.docx: expected .ods, .xls, .xlsb, .xlsm, .xlsx."
        );
    }

    #[test]
    fn a_jats_output_folder_defaults_to_markdown_beside_the_article() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("article.xml");
        let out = output_dir(&PortValues::new(), &path).unwrap();
        assert_eq!(out, root.path().join("markdown"));
        let wanted = root.path().join("out");
        let out =
            output_dir(&PortValues::new().with("out_dir", wanted.display().to_string()), &path).unwrap();
        assert_eq!(out, wanted);
    }
}
