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
//! Each one ports **the planning** and stops there: which files, which folder,
//! which suffix, and Python's refusal for each mistake a person can make
//! (`No folder at …`, `Pick a file or a folder to convert.`, `book.docx: expected
//! .nxml, .xml.`). The conversion itself runs in `silk-onnx-serve`, because
//! `import bobine` loads an ONNX Runtime (§11.2), and the `POST /v1/convert` it
//! needs is a call no crate here makes yet — so `compute` reports
//! [`super::converters::CONVERT_MISSING`] once the plan is
//! good, and no output is written: a `markdown` value nothing produced would be
//! worse than an error.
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
use crate::migrate::jats_converter as migrate_jats;
use crate::migrate::{document_converter as migrate_document, excel_converter as migrate_excel};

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

/// What Cancel says: this kind plans a conversion and never runs one, so there
/// is no worker in this process to stop.
pub const NOTHING_TO_CANCEL: &str =
    "Nothing is converting: a conversion runs in the host that owns bobine, and this node only \
     plans it.";

/// `silk.document_converter`'s registry entry.
pub const DOCUMENT_ENTRY: KindEntry = KindEntry {
    id: "silk.document_converter",
    declaration: DOCUMENT_DECLARATION,
    make: new_document_kernel,
    migrate: migrate_document_state,
    supersedes: &["SilkDocumentConverterNode"],
    dropped_ports: &[],
    renamed_ports: &[],
};

/// `silk.excel_converter`'s registry entry.
pub const EXCEL_ENTRY: KindEntry = KindEntry {
    id: "silk.excel_converter",
    declaration: EXCEL_DECLARATION,
    make: new_excel_kernel,
    migrate: migrate_excel_state,
    supersedes: &["SilkExcelConverterNode"],
    dropped_ports: &[],
    renamed_ports: &[],
};

/// `silk.jats_converter`'s registry entry.
pub const JATS_ENTRY: KindEntry = KindEntry {
    id: "silk.jats_converter",
    declaration: JATS_DECLARATION,
    make: new_jats_kernel,
    migrate: migrate_jats_state,
    supersedes: &["SilkJatsConverterNode"],
    dropped_ports: &[],
    renamed_ports: &[],
};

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

/// §18's V6 migrations for the three converters.
pub fn migrate_document_state(from_version: u32, state: Value) -> Value {
    migrate_document::migrate_state(from_version, &state)
}

/// The Excel converter's migration.
pub fn migrate_excel_state(from_version: u32, state: Value) -> Value {
    migrate_excel::migrate_state(from_version, &state)
}

/// The JATS converter's migration.
pub fn migrate_jats_state(from_version: u32, state: Value) -> Value {
    migrate_jats::migrate_state(from_version, &state)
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
        cx.display("status", json!(document_status(&files, &out)));
        Err(NodeError::new(converters::CONVERT_MISSING))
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
                Err(NodeError::new(converters::CONVERT_MISSING))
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
                Err(NodeError::new(converters::CONVERT_MISSING))
            }
        }
    }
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

    #[test]
    fn a_folder_is_planned_and_then_names_the_host_that_converts_it() {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("paper.pdf"), b"").unwrap();
        let folder = root.path().display().to_string();
        let (outputs, status, error) = run(DocumentConverterKernel, PortValues::new().with("folder", folder));
        assert!(outputs.is_none(), "nothing is written until the host converts it");
        assert_eq!(error.unwrap(), converters::CONVERT_MISSING);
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
        assert_eq!(error.unwrap(), converters::CONVERT_MISSING);
        assert_eq!(status, "Reading book.xlsx.");
    }

    #[test]
    fn a_jats_converter_plans_its_output_folder_before_it_stops() {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("article.nxml"), b"").unwrap();
        let source = root.path().join("article.nxml").display().to_string();
        let (_outputs, status, error) = run(JatsConverterKernel, PortValues::new().with("source", source));
        assert_eq!(error.unwrap(), converters::CONVERT_MISSING);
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

    #[test]
    fn the_declarations_are_the_ones_the_registry_publishes() {
        let declaration = DocumentConverterKernel::declaration();
        assert_eq!(declaration["kind"], "silk.document_converter");
        assert_eq!(declaration["meta"]["supersedes"][0], "SilkDocumentConverterNode");
        let declaration = ExcelConverterKernel::declaration();
        assert_eq!(declaration["kind"], "silk.excel_converter");
        assert_eq!(declaration["outputs"][1]["datatype"], "list");
        let declaration = JatsConverterKernel::declaration();
        assert_eq!(declaration["kind"], "silk.jats_converter");
        assert_eq!(declaration["state"]["api"], 1);
    }
}
