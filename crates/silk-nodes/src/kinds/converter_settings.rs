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
//! ## The Check button, and why it asks a host
//!
//! Python probed its own site-packages: which of bobine's models were cached and
//! whether an ONNX Runtime was importable. Neither is a fact about this process
//! any more — an ONNX Runtime here is what §3.3 forbids, so the *host* owns both
//! — so **Check** leases the `bobine-plugin` converter host and asks its
//! `GET /health`, whose `warm_converters[]` rows are the converters it has
//! open (and their settings). A host that cannot start is the button's message,
//! in the manager's own words (which name the plugin to install and every place
//! Silk looked).
//!
//! `describe`'s "no onnxruntime installed, PDFs fall back to the text layer"
//! warning is gone for the same reason: it described a process that no longer
//! converts anything.

use serde_json::{json, Value};

use crate::kernel::{ActionOutcome, NodeError, PortValues, SilkCx, SilkKernel};
use crate::registry::KindEntry;

use super::converters;

/// The kind's declaration (`declarations/silk.converter_settings.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.converter_settings.json");

/// `silk.converter_settings`'s registry entry.
pub const ENTRY: KindEntry =
    KindEntry { id: "silk.converter_settings", declaration: DECLARATION, make: new_kernel };

/// A new `silk.converter_settings` kernel.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(ConverterSettingsKernel)
}

/// The action control that asks a host which models it can serve (Python's
/// `btn_check`).
pub const CHECK: &str = "btn_check";

/// What [`SilkCx::wait`] names for the model check, in both of its errors.
pub const CHECKING: &str = "checking a converter host's models";

/// How long the check gets: a lease starts a host (`START_TIMEOUT`), so this is
/// the manager's bound with room for the list itself.
pub const CHECK_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);

/// The warm converters a converter host reports, asked through the bridge.
///
/// Lease, `GET /health`, release — one [`SilkCx::wait`] for the three, exactly
/// as [`super::converters::convert_file`] does for a conversion. bobine's own
/// `/health` shape carries `warm_converters[]` (one per open converter, with
/// its settings and per-pass describe), so an empty list means nothing is
/// cached *or* loaded yet.
fn check_models(cx: &SilkCx<'_>) -> Result<Vec<Value>, NodeError> {
    let Some(manager) = cx.runtime().map(|runtime| runtime.converters.clone()) else {
        return Err(crate::kernel::detached_error(CHECKING));
    };
    let policy = silk_runtime::OnnxDevicePolicy::Auto;
    match cx.wait(CHECKING, CHECK_TIMEOUT, async move {
        let lease = manager.ensure_converter(policy).await?;
        let warm = lease.health().await.map(|health| {
            health.get("warm_converters").and_then(Value::as_array).cloned().unwrap_or_default()
        });
        lease.release().await;
        warm
    }) {
        Ok(Ok(models)) => Ok(models),
        Err(error) => Err(error),
        Ok(Err(error)) => Err(NodeError::new(format!("Model check failed: {error}"))),
    }
}

/// The check's line: the host's warm converters, by their settings, or the
/// honest "nothing yet" sentence an empty bobine host deserves.
fn models_text(models: &[Value]) -> String {
    if models.is_empty() {
        return "Model check: this host serves no model yet (its cache is empty and nothing is \
                loaded); the first conversion downloads what it needs."
            .to_string();
    }
    let names: Vec<String> = models
        .iter()
        .enumerate()
        .map(|(index, row)| {
            let settings = row.get("settings").cloned().unwrap_or(Value::Null);
            let device = settings.get("device").and_then(Value::as_str).unwrap_or("auto");
            let precision = settings.get("precision").and_then(Value::as_str).unwrap_or("auto");
            let busy = row.get("busy").and_then(Value::as_bool).unwrap_or(false);
            format!(
                "converter {} (device {device}, precision {precision}{})",
                index + 1,
                if busy { ", busy" } else { "" }
            )
        })
        .collect();
    format!("Model check: {} warm converter(s) on this host -- {}.", names.len(), names.join(", "))
}

descriptor_node! {
    /// The `silk.converter_settings` kernel.
    ConverterSettingsKernel = DECLARATION, "settings", |inputs: &PortValues, _cx: &mut SilkCx<'_>| {
        let settings = converters::settings_from(inputs);
        Ok((format!("{}.", converters::describe(&settings)), settings))
    },
    /// The `Model check` button: what this host has, read once, shown on the node.
    action |_this: &mut Self, action: &str, cx: &mut SilkCx<'_>| {
        match action {
            CHECK => {
                let models = check_models(cx)?;
                cx.display("status", json!(models_text(&models)));
                Ok(ActionOutcome::Continue)
            }
            _ => Ok(ActionOutcome::Continue),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kinds::samples;
    use crate::ports;
    use crate::sinks::RecordingSink;

    fn compute(inputs: PortValues) -> (Value, String) {
        samples::described(&mut ConverterSettingsKernel, inputs, "uid-settings", "settings")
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
    fn the_check_button_asks_the_host_that_owns_the_answer() {
        let mut sink = RecordingSink::new();
        let mut cx = SilkCx::detached("uid-settings", &mut sink);
        let error = ConverterSettingsKernel.on_action(CHECK, &mut cx).unwrap_err();
        assert_eq!(error.message, crate::kernel::detached_error(CHECKING).message);
        assert_eq!(
            error.message,
            "checking a converter host's models needs Silk's runtime and this node was computed \
             without one"
        );
        // Any other action is not this node's, and is not an error.
        assert_eq!(
            ConverterSettingsKernel.on_action("something_else", &mut cx).unwrap(),
            ActionOutcome::Continue
        );
    }

    /// The check's line reads the host's `warm_converters[]` rows, and an
    /// empty cache is said in words rather than as a count of zero.
    #[test]
    fn a_model_list_reads_as_the_hosts_rows() {
        let empty = models_text(&[]);
        assert!(empty.starts_with("Model check: this host serves no model yet"), "{empty}");
        let rows = vec![
            json!({"settings": {"device": "cuda", "precision": "fp16"}, "busy": false}),
            json!({"settings": {"device": "auto", "precision": "auto"}, "busy": true}),
        ];
        let line = models_text(&rows);
        assert_eq!(
            line,
            "Model check: 2 warm converter(s) on this host -- converter 1 (device cuda, \
             precision fp16), converter 2 (device auto, precision auto, busy)."
        );
    }

    #[test]
    fn the_declaration_is_the_one_the_registry_publishes() {
        let declaration = ConverterSettingsKernel::declaration();
        assert_eq!(declaration["kind"], "silk.converter_settings");
        assert!(
            declaration["meta"].get("supersedes").is_none(),
            "SilkConverterSettingsNode: a v7 declaration aliases no V6 class"
        );
        assert_eq!(declaration["state"]["api"], 2);
    }
}
