// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.converter_settings` (§15.1 row 40): `SilkConverterSettingsNode`, form **D**.
//!
//! bobine's options on a `bobine_settings` wire: the route a PDF page takes (the
//! text layer only, plus formula OCR, plus layout and OCR where needed, or
//! everywhere), the device and precision the models run at, the table backend,
//! and the image, heading, DPI, OCR-language and cache rows.
//!
//! This kind ports **completely**, because its output is plain data: a graph can
//! be built, saved and read back with the settings a conversion would use,
//! whether or not a converter host is up. The settings are read through
//! [`super::converters::clean_settings`], which is the one place their words are
//! checked, and the status line is the same `describe` the converters print.
//!
//! Two rows Python probed are not probed here, both for the same reason: an ONNX
//! Runtime in Weave's process is what §3.3 forbids, so the *host* owns them.
//!
//! * the **Check models** button (which of bobine's models are cached, and
//!   whether an ONNX Runtime is installed) is `silk-onnx-serve`'s to answer:
//!   `on_action` reports [`super::converters::CHECK_MISSING`];
//! * `describe`'s "no onnxruntime installed, PDFs fall back to the text layer"
//!   warning was a probe of this process's site-packages, which no longer
//!   describes where the conversion runs.

use serde_json::{json, Value};

use crate::kernel::{ActionOutcome, NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::registry::KindEntry;

use super::converters;
use super::parse_declaration;
use crate::migrate::converter_settings as migrate;

/// The kind's declaration (`declarations/silk.converter_settings.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.converter_settings.json");

/// `silk.converter_settings`'s registry entry.
pub const ENTRY: KindEntry = KindEntry {
    id: "silk.converter_settings",
    declaration: DECLARATION,
    make: new_kernel,
    migrate: migrate_state,
    supersedes: &["SilkConverterSettingsNode"],
    dropped_ports: &[],
    renamed_ports: &[],
};

/// A new `silk.converter_settings` kernel.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(ConverterSettingsKernel)
}

/// §18's V6 migration for this kind, in `migrate::converter_settings`.
pub fn migrate_state(from_version: u32, state: Value) -> Value {
    migrate::migrate_state(from_version, &state)
}

/// The `silk.converter_settings` kernel.
#[derive(Debug, Default)]
pub struct ConverterSettingsKernel;

impl SilkKernel for ConverterSettingsKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let settings = converters::settings_from(inputs);
        cx.display("status", json!(format!("{}.", converters::describe(&settings))));
        Ok(Outputs::new().with("settings", settings))
    }

    fn on_action(&mut self, action: &str, _cx: &mut SilkCx<'_>) -> Result<ActionOutcome, NodeError> {
        match action {
            "btn_check" => Err(NodeError::new(converters::CHECK_MISSING)),
            _ => Ok(ActionOutcome::Continue),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ports;
    use crate::sinks::RecordingSink;

    fn compute(inputs: PortValues) -> (Value, String) {
        let mut sink = RecordingSink::new();
        let settings = {
            let mut cx = SilkCx::detached("uid-settings", &mut sink);
            ConverterSettingsKernel
                .compute(&inputs, &mut cx)
                .expect("settings are always data")
                .get("settings")
                .cloned()
                .unwrap_or(Value::Null)
        };
        let status = sink.last_display("status").and_then(Value::as_str).unwrap_or("").to_string();
        (settings, status)
    }

    #[test]
    fn a_fresh_node_puts_the_defaults_on_the_wire() {
        let (settings, status) = compute(PortValues::new());
        assert_eq!(settings, converters::default_settings());
        ports::validate("bobine_settings", &settings).expect("a bobine_settings map");
        assert_eq!(status, "route auto, device auto, precision auto, tables slanet.");
    }

    #[test]
    fn the_rows_it_is_given_are_the_ones_on_the_wire() {
        let (settings, status) = compute(
            PortValues::new()
                .with("routing", "never")
                .with("extract_images", false)
                .with("cache_dir", "C:/cache"),
        );
        assert_eq!(settings["routing"], "never");
        assert_eq!(settings["extract_images"], false);
        assert_eq!(settings["cache_dir"], "C:/cache");
        assert_eq!(status, "route never, tables slanet.");
    }

    #[test]
    fn the_check_button_names_the_host_that_owns_the_answer() {
        let mut sink = RecordingSink::new();
        let mut cx = SilkCx::detached("uid-settings", &mut sink);
        let error = ConverterSettingsKernel.on_action("btn_check", &mut cx).unwrap_err();
        assert_eq!(error.message, converters::CHECK_MISSING);
        // Any other action is not this node's, and is not an error.
        assert_eq!(
            ConverterSettingsKernel.on_action("something_else", &mut cx).unwrap(),
            ActionOutcome::Continue
        );
    }

    #[test]
    fn the_declaration_is_the_one_the_registry_publishes() {
        let declaration = ConverterSettingsKernel::declaration();
        assert_eq!(declaration["kind"], "silk.converter_settings");
        assert_eq!(declaration["meta"]["supersedes"][0], "SilkConverterSettingsNode");
        assert_eq!(declaration["state"]["api"], 2);
    }
}
