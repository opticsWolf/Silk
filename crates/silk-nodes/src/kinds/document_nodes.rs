// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The three converters (§15.1 rows 37–39), form **D**.
//!
//! * `silk.document_converter` — a PDF, Office, JATS or text file, or a folder of
//!   them, to Markdown with page progress;
//! * `silk.excel_converter` — a workbook to Markdown tables, sheet names, a CSV
//!   per sheet and the cell JSON;
//! * `silk.jats_converter` — a JATS XML article to Markdown with LaTeX math, its
//!   title and its counts.
//!
//! Each one ports **the planning** — which files, which folder, which suffix,
//! and Python's refusal for each mistake a person can make (`No folder at …`,
//! `Pick a file or a folder to convert.`, `book.docx: expected .nxml, .xml.`) —
//! and then converts through the runtime's converter host: one `POST
//! /v1/convert` per file, through [`super::converters::convert_file`], because
//! `import bobine` loads an ONNX Runtime (§11.2). Progress is per file (a file
//! in ten of twelve raises the bar by the tenth), which is the honest unit: the
//! bridge holds the compute thread for the file it is converting.
//!
//! Nothing is written by this process. The host writes the Markdown and the
//! workbook's CSV siblings beside the output folder it was given; a node reads
//! them back for the `markdown`/`json` ports and publishes the paths.
//!
//! The output *ports* are the V6 ones (so a saved graph's wires still land), and
//! the empty case is Python's: a converter with no file picked shows its hint and
//! emits `null` on every port rather than failing.

use std::path::PathBuf;

use serde_json::{json, Value};

use crate::kernel::{ActionOutcome, NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::registry::KindEntry;

use super::converters;
use super::file_path;
use super::parse_declaration;

/// `silk.document_converter`'s declaration.
pub const DOCUMENT_DECLARATION: &str = include_str!("../../declarations/silk.document_converter.json");
/// `silk.excel_converter`'s declaration.
pub const EXCEL_DECLARATION: &str = include_str!("../../declarations/silk.excel_converter.json");
/// `silk.jats_converter`'s declaration.
pub const JATS_DECLARATION: &str = include_str!("../../declarations/silk.jats_converter.json");

/// The action control that starts a conversion (Python's `btn_run`).
pub const RUN: &str = "btn_run";

/// The action control that stops one (Python's `btn_cancel`).
pub const CANCEL: &str = "btn_cancel";

/// What Cancel says: the conversion runs in the host that owns bobine, so a
/// node in this process has no worker to stop.
pub const NOTHING_TO_CANCEL: &str =
    "Nothing to cancel: the conversion runs in the host that owns bobine, and this node waits for \
     it -- stopping it is the host's idle timer, not this button.";

/// `silk.document_converter`'s registry entry.
pub const DOCUMENT_ENTRY: KindEntry =
    KindEntry { id: "silk.document_converter", declaration: DOCUMENT_DECLARATION, make: new_document_kernel };

/// `silk.excel_converter`'s registry entry.
pub const EXCEL_ENTRY: KindEntry =
    KindEntry { id: "silk.excel_converter", declaration: EXCEL_DECLARATION, make: new_excel_kernel };

/// `silk.jats_converter`'s registry entry.
pub const JATS_ENTRY: KindEntry =
    KindEntry { id: "silk.jats_converter", declaration: JATS_DECLARATION, make: new_jats_kernel };

/// A new `silk.document_converter` kernel.
pub fn new_document_kernel() -> Box<dyn SilkKernel> {
    Box::new(DocumentConverterKernel)
}

/// A new `silk.excel_converter` kernel.
pub fn new_excel_kernel() -> Box<dyn SilkKernel> {
    Box::new(ExcelConverterKernel)
}

/// A new `silk.jats_converter` kernel.
pub fn new_jats_kernel() -> Box<dyn SilkKernel> {
    Box::new(JatsConverterKernel)
}

/// The status a document conversion shows once it knows what it would convert.
pub fn document_status(files: &[PathBuf], out: &std::path::Path) -> String {
    format!("Converting {} file(s) into {}.", files.len(), out.display())
}

/// The `silk.document_converter` kernel.
#[derive(Debug, Default)]
pub struct DocumentConverterKernel;

impl SilkKernel for DocumentConverterKernel {
    fn declaration() -> Value {
        parse_declaration(DOCUMENT_DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let (files, out) = converters::plan_document(inputs)?;
        let settings = converters::settings_from(inputs);
        cx.display("status", json!(document_status(&files, &out)));
        let mut done: Vec<(PathBuf, silk_runtime::ConvertResponse)> = Vec::new();
        let mut texts: Vec<String> = Vec::new();
        let mut failed: Vec<Value> = Vec::new();
        for (index, path) in files.iter().enumerate() {
            // One folder per file, as Python's `out / path.stem`: two documents
            // in one folder must not overwrite each other's `paper.md`.
            let target = out.join(file_path::stem(path));
            let converted = converters::convert_file(cx, path, &target, &settings)
                .and_then(|response| Ok((converters::markdown_of(&response)?, response)));
            match converted {
                Ok((text, response)) => {
                    texts.push(text);
                    done.push((path.clone(), response));
                }
                // One bad file in a folder does not end the run; a single file
                // has nobody to carry on for, so its failure is the node's.
                Err(error) if files.len() == 1 => return Err(error),
                Err(error) => failed.push(json!({
                    "source": path.display().to_string(),
                    "error": error.message,
                })),
            }
            cx.progress(percent(index + 1, files.len()), Some(&file_path::file_name(path)));
        }
        let markdown = if files.len() == 1 {
            texts.pop().unwrap_or_default()
        } else {
            done.iter()
                .zip(&texts)
                .map(|((path, _), text)| format!("<!-- {} -->\n{text}", file_path::file_name(path)))
                .collect::<Vec<String>>()
                .join("\n\n")
        };
        let pages: usize = done.iter().map(|(_, response)| response.page_count).sum();
        let status = format!(
            "Converted {} of {} file(s), {pages} page(s), into {}.{}",
            done.len(),
            files.len(),
            out.display(),
            match failed.first() {
                Some(first) => format!(" {} failed: {}", failed.len(), first["error"].as_str().unwrap_or("")),
                None => String::new(),
            }
        );
        cx.display("status", json!(status));
        let report = json!({
            "files": done.iter().map(|(path, response)| report_row(path, response)).collect::<Vec<Value>>(),
            "failed": failed,
            "settings": settings,
        });
        Ok(Outputs::new()
            .with("markdown", markdown)
            .with(
                "md_path",
                done.first().map(|(_, response)| json!(path_value(&response.md_path))).unwrap_or(Value::Null),
            )
            .with("output_dir", out.display().to_string())
            .with("report", report))
    }

    fn on_action(&mut self, action: &str, cx: &mut SilkCx<'_>) -> Result<ActionOutcome, NodeError> {
        match action {
            // Python wired Convert straight to `self.execute`: the click is one
            // more evaluation, and that evaluation is what names the host.
            RUN => Ok(ActionOutcome::Reevaluate),
            // Python's `cancel_compute` stopped its own worker. Nothing runs in
            // this process, so the honest answer is the sentence, not silence.
            CANCEL => {
                cx.display("status", json!(NOTHING_TO_CANCEL));
                Ok(ActionOutcome::Continue)
            }
            _ => Ok(ActionOutcome::Continue),
        }
    }
}

/// The `silk.excel_converter` kernel.
#[derive(Debug, Default)]
pub struct ExcelConverterKernel;

impl SilkKernel for ExcelConverterKernel {
    fn declaration() -> Value {
        parse_declaration(EXCEL_DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        match converters::source_path(inputs, converters::EXCEL_SUFFIXES)? {
            None => {
                cx.display("status", json!(converters::PICK_A_FILE));
                Ok(empty(&["markdown", "sheets", "csv_by_sheet", "json"]))
            }
            Some(path) => {
                cx.display("status", json!(format!("Reading {}.", file_path::file_name(&path))));
                let settings = converters::default_settings();
                let target = workbook_dir(&path);
                let response = converters::convert_file(cx, &path, &target, &settings)?;
                cx.progress(100.0, Some(&file_path::file_name(&path)));
                let (sheets, csv_by_sheet, json) = converters::excel_siblings(&response)?;
                let markdown = converters::markdown_of(&response)?;
                cx.display(
                    "status",
                    json!(format!(
                        "{}: {} sheet(s) -- {}{}.",
                        file_path::file_name(&path),
                        sheets.len(),
                        sheets.iter().take(6).cloned().collect::<Vec<String>>().join(", "),
                        if sheets.len() > 6 { "..." } else { "" }
                    )),
                );
                Ok(Outputs::new()
                    .with("markdown", markdown)
                    .with("sheets", json!(sheets))
                    .with("csv_by_sheet", Value::Object(csv_by_sheet))
                    .with("json", json))
            }
        }
    }
}

/// The `silk.jats_converter` kernel.
#[derive(Debug, Default)]
pub struct JatsConverterKernel;

impl SilkKernel for JatsConverterKernel {
    fn declaration() -> Value {
        parse_declaration(JATS_DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        match converters::source_path(inputs, converters::JATS_SUFFIXES)? {
            None => {
                cx.display("status", json!(converters::PICK_A_FILE));
                Ok(empty(&["markdown", "md_path", "title", "info"]))
            }
            Some(path) => {
                let out = converters::output_dir(inputs, &path)?;
                cx.display(
                    "status",
                    json!(format!("Reading {} into {}.", file_path::file_name(&path), out.display())),
                );
                let settings = converters::settings_from(inputs);
                let response = converters::convert_file(cx, &path, &out, &settings)?;
                cx.progress(100.0, Some(&file_path::file_name(&path)));
                let markdown = converters::markdown_of(&response)?;
                let title = title_of(&markdown).unwrap_or_else(|| file_path::stem(&path));
                cx.display(
                    "status",
                    json!(format!(
                        "{title}: {} page(s), {} figure(s), {} data file(s).",
                        response.page_count,
                        response.image_count,
                        response.data_files.len()
                    )),
                );
                Ok(Outputs::new()
                    .with("markdown", markdown)
                    .with("md_path", path_value(&response.md_path))
                    .with("title", title)
                    .with(
                        "info",
                        json!({
                            "pages": response.page_count,
                            "figures": response.image_count,
                            "data_files": response.data_files.iter().map(|path| json!(path_value(path)))
                                .collect::<Vec<Value>>(),
                            "describe": response.describe,
                        }),
                    ))
            }
        }
    }
}

/// How far through a folder of files one evaluation is, as a percentage.
fn percent(done: usize, total: usize) -> f64 {
    if total == 0 {
        return 100.0;
    }
    (done as f64) * 100.0 / (total as f64)
}

/// Where a workbook's Markdown and its CSV siblings go: `markdown` beside it,
/// which is the folder the document converter uses for a single file too.
fn workbook_dir(path: &std::path::Path) -> PathBuf {
    path.parent().map(std::path::Path::to_path_buf).unwrap_or_else(|| PathBuf::from(".")).join("markdown")
}

/// One file of a conversion, as the `report` port carries it. Python's per-file
/// dict, minus the Markdown text itself (it is on the wire below, once).
fn report_row(source: &std::path::Path, response: &silk_runtime::ConvertResponse) -> Value {
    json!({
        "source": source.display().to_string(),
        "md_path": path_value(&response.md_path),
        "pages": response.page_count,
        "images": response.image_count,
        "image_dir": path_value(&response.image_dir),
        "data_files": response.data_files.iter().map(|path| json!(path_value(path)))
            .collect::<Vec<Value>>(),
        "describe": response.describe,
    })
}

/// A path as a port carries it: the display form, which is what a person picked.
fn path_value(path: &std::path::Path) -> String {
    path.display().to_string()
}

/// A JATS article's title: its first level-one heading, which is what bobine
/// writes for `<article-title>`.
fn title_of(markdown: &str) -> Option<String> {
    markdown
        .lines()
        .map(str::trim)
        .find_map(|line| line.strip_prefix("# "))
        .map(str::trim)
        .filter(|title| !title.is_empty())
        .map(str::to_string)
}

/// Every port of an empty converter: `null`, as Python emitted when nothing was
/// picked yet.
fn empty(ports: &[&str]) -> Outputs {
    let mut outputs = Outputs::new();
    for port in ports {
        outputs.insert(*port, Value::Null);
    }
    outputs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sinks::RecordingSink;

    fn run(kernel: impl SilkKernel, inputs: PortValues) -> (Option<Outputs>, String, Option<String>) {
        let mut kernel = Box::new(kernel) as Box<dyn SilkKernel>;
        let mut sink = RecordingSink::new();
        let (result, status) = {
            let mut cx = SilkCx::detached("uid-converter", &mut sink);
            let result = kernel.compute(&inputs, &mut cx);
            let status = sink.last_display("status").and_then(Value::as_str).unwrap_or("").to_string();
            (result, status)
        };
        match result {
            Ok(outputs) => (Some(outputs), status, None),
            Err(error) => (None, status, Some(error.message)),
        }
    }

    /// The one sentence a detached context gets: the bridge's, naming the call
    /// rather than a missing service — a conversion *does* exist now, it just
    /// needs the runtime that owns the host.
    #[test]
    fn a_folder_is_planned_and_then_asks_for_the_host_that_converts_it() {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("paper.pdf"), b"").unwrap();
        let folder = root.path().display().to_string();
        let (outputs, status, error) = run(DocumentConverterKernel, PortValues::new().with("folder", folder));
        assert!(outputs.is_none(), "nothing is converted without the runtime");
        assert_eq!(error.unwrap(), crate::kernel::detached_error(converters::CONVERTING).message);
        assert_eq!(status, document_status(&[root.path().join("paper.pdf")], &root.path().join("markdown")));
    }

    #[test]
    fn a_document_converter_refuses_what_it_cannot_convert_with_pythons_words() {
        let (_outputs, _status, error) =
            run(DocumentConverterKernel, PortValues::new().with("folder", "/nowhere/at/all"));
        assert_eq!(error.unwrap(), "No folder at /nowhere/at/all.");
        let (_outputs, _status, error) = run(DocumentConverterKernel, PortValues::new());
        assert_eq!(error.unwrap(), "Pick a file or a folder to convert.");
    }

    #[test]
    fn an_excel_converter_with_no_file_emits_nulls_and_its_hint() {
        let (outputs, status, error) = run(ExcelConverterKernel, PortValues::new());
        assert_eq!(error, None, "nothing picked is not a failure");
        let outputs = outputs.expect("four null ports");
        assert_eq!(outputs.len(), 4);
        assert!(outputs.get("markdown").unwrap().is_null());
        assert_eq!(status, converters::PICK_A_FILE);
    }

    #[test]
    fn an_excel_converter_reads_only_workbooks_and_says_what_it_wanted() {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("paper.pdf"), b"").unwrap();
        let source = root.path().join("paper.pdf").display().to_string();
        let (outputs, _status, error) = run(ExcelConverterKernel, PortValues::new().with("source", source));
        assert!(outputs.is_none());
        assert_eq!(error.unwrap(), "paper.pdf: expected .ods, .xls, .xlsb, .xlsm, .xlsx.");
        // A workbook gets as far as the host.
        std::fs::write(root.path().join("book.xlsx"), b"").unwrap();
        let source = root.path().join("book.xlsx").display().to_string();
        let (_outputs, status, error) = run(ExcelConverterKernel, PortValues::new().with("source", source));
        assert_eq!(error.unwrap(), crate::kernel::detached_error(converters::CONVERTING).message);
        assert_eq!(status, "Reading book.xlsx.");
    }

    #[test]
    fn a_jats_converter_plans_its_output_folder_before_it_stops() {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("article.nxml"), b"").unwrap();
        let source = root.path().join("article.nxml").display().to_string();
        let (_outputs, status, error) = run(JatsConverterKernel, PortValues::new().with("source", source));
        assert_eq!(error.unwrap(), crate::kernel::detached_error(converters::CONVERTING).message);
        assert_eq!(status, format!("Reading article.nxml into {}.", root.path().join("markdown").display()));
        let (outputs, status, error) = run(JatsConverterKernel, PortValues::new());
        assert_eq!(error, None);
        assert_eq!(outputs.expect("four null ports").len(), 4);
        assert_eq!(status, converters::PICK_A_FILE);
    }

    #[test]
    fn the_convert_button_is_one_more_evaluation_and_cancel_says_why_not() {
        let mut sink = RecordingSink::new();
        {
            let mut cx = SilkCx::detached("uid-converter", &mut sink);
            assert_eq!(DocumentConverterKernel.on_action(RUN, &mut cx).unwrap(), ActionOutcome::Reevaluate);
            assert_eq!(DocumentConverterKernel.on_action(CANCEL, &mut cx).unwrap(), ActionOutcome::Continue);
        }
        assert_eq!(sink.last_display("status"), Some(&json!(NOTHING_TO_CANCEL)));
        // A converter that is not the document one has no buttons at all.
        let mut cx = SilkCx::detached("uid-converter", &mut sink);
        assert_eq!(ExcelConverterKernel.on_action(RUN, &mut cx).unwrap(), ActionOutcome::Continue);
        assert_eq!(JatsConverterKernel.on_action(CANCEL, &mut cx).unwrap(), ActionOutcome::Continue);
    }

    /// The route row and bobine's key are one word apart, and the wrong word is
    /// silently dropped by the host: a conversion would run on `auto` whatever
    /// the row said.
    #[test]
    fn the_settings_travel_as_bobines_keys() {
        let settings = converters::clean_settings(Some(&json!({"routing": "never", "device": "cuda"})));
        let body = converters::convert_settings(&settings);
        assert_eq!(body["routing_mode"], "never", "the route is `routing_mode` on the host");
        assert!(body.get("routing").is_none(), "and not `routing`, which the host drops");
        assert_eq!(body["device"], "cuda");
        // A map that already spells the host's key keeps it.
        let already = json!({"routing": "auto", "routing_mode": "surgical"});
        assert_eq!(converters::convert_settings(&already)["routing_mode"], "surgical");
    }

    #[test]
    fn the_device_row_is_a_policy_the_host_resolves() {
        let policy = |settings: Value| converters::device_policy(&settings);
        assert_eq!(policy(json!({})), silk_runtime::OnnxDevicePolicy::Auto);
        assert_eq!(policy(json!({"device": "auto"})), silk_runtime::OnnxDevicePolicy::Auto);
        assert_eq!(policy(json!({"device": "cpu"})), silk_runtime::OnnxDevicePolicy::Cpu);
        assert_eq!(policy(json!({"device": "cuda"})), silk_runtime::OnnxDevicePolicy::Cuda);
        assert_eq!(
            policy(json!({"device": "tpu"})),
            silk_runtime::OnnxDevicePolicy::Auto,
            "an unknown word auto"
        );
    }

    #[test]
    fn a_workbooks_siblings_are_its_sheets_and_its_dump() {
        let root = tempfile::tempdir().unwrap();
        let json_path = root.path().join("book.json");
        std::fs::write(&json_path, br#"{"sheets": 2}"#).unwrap();
        let response = silk_runtime::ConvertResponse {
            data_files: vec![
                root.path().join("book.Sheet1.csv"),
                root.path().join("book.Sheet_2.csv"),
                json_path,
            ],
            ..silk_runtime::ConvertResponse::default()
        };
        let (sheets, by_sheet, json) = converters::excel_siblings(&response).unwrap();
        assert_eq!(sheets, vec!["Sheet1".to_string(), "Sheet_2".to_string()]);
        assert_eq!(by_sheet["Sheet1"], json!(root.path().join("book.Sheet1.csv").display().to_string()));
        assert_eq!(json, r#"{"sheets": 2}"#, "the dump is read back for the `json` port");
        // A conversion with no siblings answers empty ports rather than failing.
        let (sheets, by_sheet, json) =
            converters::excel_siblings(&silk_runtime::ConvertResponse::default()).unwrap();
        assert!(sheets.is_empty() && by_sheet.is_empty() && json.is_empty());
    }

    #[test]
    fn a_result_file_that_cannot_be_read_is_an_error_that_names_it() {
        let root = tempfile::tempdir().unwrap();
        let response = silk_runtime::ConvertResponse {
            md_path: root.path().join("gone.md"),
            data_files: vec![root.path().join("gone.json")],
            ..silk_runtime::ConvertResponse::default()
        };
        let error = converters::markdown_of(&response).unwrap_err();
        assert!(error.message.contains("gone.md"), "{}", error.message);
        let error = converters::excel_siblings(&response).unwrap_err();
        assert!(error.message.contains("gone.json"), "{}", error.message);
        // An empty document is a result, not an error.
        std::fs::write(root.path().join("gone.md"), "").unwrap();
        assert_eq!(converters::markdown_of(&response).unwrap(), "");
    }

    #[test]
    fn a_articles_title_is_its_first_level_one_heading() {
        assert_eq!(title_of("# A Token-Level Study\n\ntext").as_deref(), Some("A Token-Level Study"));
        assert_eq!(title_of("no heading at all"), None);
        assert_eq!(title_of("#   \n"), None, "an empty heading is not a title");
        assert_eq!(title_of("## Sub\n"), None, "only a level one heading is the title");
    }

    #[test]
    fn the_declarations_are_the_ones_the_registry_publishes() {
        let declaration = DocumentConverterKernel::declaration();
        assert_eq!(declaration["kind"], "silk.document_converter");
        assert!(
            declaration["meta"].get("supersedes").is_none(),
            "SilkDocumentConverterNode: a v7 declaration aliases no V6 class"
        );
        let declaration = ExcelConverterKernel::declaration();
        assert_eq!(declaration["kind"], "silk.excel_converter");
        assert_eq!(declaration["ports"]["outputs"][1]["type"], "list");
        let declaration = JatsConverterKernel::declaration();
        assert_eq!(declaration["kind"], "silk.jats_converter");
        assert_eq!(declaration["state"]["api"], 2);
    }
}
