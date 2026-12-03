// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.inference_settings` (§15.1 row 16): `AgentInferenceSettingsNode`, form
//! **D** — a declaration and a kernel, no renderer.
//!
//! One job: turn the samplers a person set into the `gen_params` map the
//! loaders put on a model wire. Python's `compute` is a list of
//! checkbox-gated keys, and this is that list, in its order, with its
//! defaults — a graph that sampled at `top_p = 0.95` must keep sampling there.
//!
//! ## What the port carries
//!
//! `gen_params` (§5.1) has three states per key, and Python distinguished them:
//!
//! * always present — `temperature`, `top_k`;
//! * present only when its toggle is on — `max_tokens`, `top_p`, `min_p`,
//!   `repeat_penalty`, `presence_penalty`, `frequency_penalty`. An *absent* key
//!   is not "use 0": it is "leave the backend's own default", which is why the
//!   toggles exist;
//! * `stop`, absent unless the comma-separated box has something in it, then a
//!   list of the non-blank entries.
//!
//! `use_top_p` defaults to **true** and the other five toggles to false, which
//! is Python's `inputs.get("use_top_p", True)`: a fresh node sends `top_p` and
//! nothing else it was not asked for.
//!
//! ## What differs from Python
//!
//! Nothing in the port value. The preset bar (`preset`, a `PresetBarWidget`) is
//! a control here and a store behind `functions/presets.py` there; saving and
//! recalling a named preset is the preset store's job (`~/.weave/silk`), not a
//! kernel's, so this kind persists the name and reads the samplers. §16's
//! renderer draws the bar; §15.1 keeps this kind form D because the bar is one
//! row of ordinary controls.

use serde_json::{json, Map, Value};

use crate::kernel::{NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::migrate::inference_settings as migrate;
use crate::registry::KindEntry;

use super::controls;
use super::parse_declaration;

/// The kind's declaration (`declarations/silk.inference_settings.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.inference_settings.json");

/// `silk.inference_settings`'s registry entry.
pub const ENTRY: KindEntry = KindEntry {
    id: "silk.inference_settings",
    declaration: DECLARATION,
    make: new_kernel,
    migrate: migrate_state,
    supersedes: &["AgentInferenceSettingsNode"],
    dropped_ports: &[],
    renamed_ports: &[],
};

/// A new `silk.inference_settings` kernel: what [`KindEntry::make`] hands a node.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(InferenceSettingsKernel::default())
}

/// §18's V6 migration for this kind, in `migrate::inference_settings`.
pub fn migrate_state(from_version: u32, state: Value) -> Value {
    migrate::migrate_state(from_version, &state)
}

/// The `silk.inference_settings` kernel.
///
/// It keeps no state: the controls *are* the state, and `gen_params` is a pure
/// function of them. Python's node held a `PresetStore` and a dirty timer, both
/// of which belong to the renderer's preset bar (§16).
#[derive(Debug, Default)]
pub struct InferenceSettingsKernel;

impl SilkKernel for InferenceSettingsKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, _cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        Ok(Outputs::new().with("gen_params", gen_params(inputs)?))
    }
}

/// The `gen_params` value these inputs describe (Python's `compute`).
///
/// A `?` on every read: a port that carries a map where a number belongs is
/// reported, not sampled around.
pub fn gen_params(inputs: &PortValues) -> Result<Value, NodeError> {
    let mut params = Map::new();
    params.insert("temperature".into(), json!(controls::number(inputs, "temperature", 0.7)?));
    params.insert("top_k".into(), json!(controls::int(inputs, "top_k", 40)?));

    if controls::flag(inputs, "use_max_tokens", false)? {
        params.insert("max_tokens".into(), json!(controls::int(inputs, "max_tokens", 1024)?));
    }
    if controls::flag(inputs, "use_top_p", true)? {
        params.insert("top_p".into(), json!(controls::number(inputs, "top_p", 0.95)?));
    }
    if controls::flag(inputs, "use_min_p", false)? {
        params.insert("min_p".into(), json!(controls::number(inputs, "min_p", 0.0)?));
    }
    if controls::flag(inputs, "use_repeat_penalty", false)? {
        params.insert("repeat_penalty".into(), json!(controls::number(inputs, "repeat_penalty", 1.0)?));
    }
    if controls::flag(inputs, "use_presence_penalty", false)? {
        params.insert(
            "presence_penalty".into(),
            json!(controls::number(inputs, "presence_penalty", 0.0)?),
        );
    }
    if controls::flag(inputs, "use_frequency_penalty", false)? {
        params.insert(
            "frequency_penalty".into(),
            json!(controls::number(inputs, "frequency_penalty", 0.0)?),
        );
    }

    let raw_stop = controls::text_trimmed(inputs, "stop_strings", "")?;
    if !raw_stop.is_empty() {
        let stops: Vec<Value> = raw_stop
            .split(',')
            .map(str::trim)
            .filter(|stop| !stop.is_empty())
            .map(|stop| json!(stop))
            .collect();
        params.insert("stop".into(), Value::Array(stops));
    }
    Ok(Value::Object(params))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sinks::RecordingSink;

    fn compute(inputs: PortValues) -> Value {
        let mut sink = RecordingSink::new();
        let params = {
            let mut cx = SilkCx::detached("uid-settings", &mut sink);
            InferenceSettingsKernel
                .compute(&inputs, &mut cx)
                .expect("the controls of a fresh node are readable")
                .get("gen_params")
                .cloned()
                .expect("gen_params is always produced")
        };
        assert!(sink.frames().is_empty(), "this kind shows nothing: {:?}", sink.frames());
        params
    }

    #[test]
    fn a_fresh_node_sends_only_temperature_top_k_and_top_p() {
        assert_eq!(compute(PortValues::new()), json!({"temperature": 0.7, "top_k": 40, "top_p": 0.95}));
    }

    #[test]
    fn a_toggle_off_leaves_its_key_out_and_on_puts_it_back() {
        let off = compute(PortValues::new().with("use_top_p", false).with("use_max_tokens", false));
        assert_eq!(off, json!({"temperature": 0.7, "top_k": 40}));

        let on = compute(
            PortValues::new()
                .with("use_top_p", false)
                .with("use_max_tokens", true)
                .with("max_tokens", 2048),
        );
        assert_eq!(on, json!({"temperature": 0.7, "top_k": 40, "max_tokens": 2048}));
    }

    #[test]
    fn every_gated_sampler_reaches_the_port_in_pythons_order() {
        let params = compute(
            PortValues::new()
                .with("temperature", json!(0.1))
                .with("top_k", 0)
                .with("use_max_tokens", true)
                .with("use_min_p", true)
                .with("use_repeat_penalty", true)
                .with("use_presence_penalty", true)
                .with("use_frequency_penalty", true)
                .with("presence_penalty", json!(0.5))
                .with("frequency_penalty", json!(-0.25)),
        );
        let keys: Vec<&str> = params.as_object().unwrap().keys().map(String::as_str).collect();
        assert_eq!(
            keys,
            vec![
                "temperature",
                "top_k",
                "max_tokens",
                "top_p",
                "min_p",
                "repeat_penalty",
                "presence_penalty",
                "frequency_penalty"
            ],
            "Python's own insertion order, which is the order a form reads in"
        );
        assert_eq!(params["min_p"], json!(0.0));
        assert_eq!(params["repeat_penalty"], json!(1.0));
        assert_eq!(params["presence_penalty"], json!(0.5));
        assert_eq!(params["frequency_penalty"], json!(-0.25));
    }

    #[test]
    fn stop_strings_become_a_list_of_the_non_blank_entries() {
        let params = compute(PortValues::new().with("stop_strings", " </s> , , <|eot|>  "));
        assert_eq!(params["stop"], json!(["</s>", "<|eot|>"]));
        // Blank, or whitespace only, sends no key at all — `if raw_stop:`.
        assert!(compute(PortValues::new().with("stop_strings", "   ")).get("stop").is_none());
        // Separators with nothing between them are still truthy in Python, so
        // the key is sent and the list is empty: no stop string stops anything,
        // which is what the box says.
        assert_eq!(compute(PortValues::new().with("stop_strings", ",,,"))["stop"], json!([]));
    }

    #[test]
    fn a_port_that_carries_the_wrong_shape_is_reported() {
        let mut sink = RecordingSink::new();
        let mut cx = SilkCx::detached("uid-settings", &mut sink);
        let error = InferenceSettingsKernel
            .compute(&PortValues::new().with("temperature", json!({"a": 1})), &mut cx)
            .unwrap_err();
        assert_eq!(error.message, "'temperature' needs a number, got a map");
    }

    #[test]
    fn the_declaration_is_the_one_the_registry_publishes() {
        let declaration = InferenceSettingsKernel::declaration();
        assert_eq!(declaration["kind"], "silk.inference_settings");
        assert_eq!(declaration["meta"]["supersedes"][0], "AgentInferenceSettingsNode");
        assert_eq!(declaration["state"]["api"], 2);
    }
}
