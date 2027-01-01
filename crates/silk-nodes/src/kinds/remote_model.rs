// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! What the three remote-model kinds share: `silk.model_endpoint`,
//! `silk.opencode_zen` and `silk.opencode_go`.
//!
//! Python spells it twice — `ModelPickerMixin`/`connect` for the Model Endpoint
//! and `_OpenCodeEndpointBase` for the two OpenCode nodes — and the differences
//! between them are three facts: where the base URL comes from (a preset and a
//! typed URL, or a fixed plan), where the window ceiling comes from (the
//! `context_max` spinner, or the provider's catalogue), and what the node says
//! when its model list is empty. Everything else is one body of rules, so it is
//! one module here.
//!
//! ## What a remote model node decides
//!
//! 1. **The rows.** `provider`, `base_url`, `credential` (a *name*, D22),
//!    `model`, `context_length` and `supports_tools`.
//! 2. **The window.** The value, *reduced* to the ceiling the node knows — the
//!    spinner, or the catalogue's advertised window. Python's `clamp_length`:
//!    a wired-in value can exceed the slider, and the window cannot exceed the
//!    model.
//! 3. **The handle** ([`ModelHandle`]), or `None` with a status line saying what
//!    to change. Only known facts reach it: a `0` window stays absent, because an
//!    unknown window is not a small one (D25).
//!
//! ## What it does not do
//!
//! It does not ask `/models`. Python's `connect()` does, on every connect, and
//! that is the one thing here that is not portable: it is an HTTP request, and
//! §5.1's rule for this port is the opposite — "config only; nothing is probed
//! until a Model node asks". Four consequences, each said on the status line
//! rather than guessed at:
//!
//! * an empty `model` cannot borrow the single model a one-model server serves
//!   — there is no listing to read it from — so the node says "Pick a model.";
//! * the "N model(s) advertised" count is absent, because nothing was asked;
//! * a handle carries **no `pricing`**. The price is a fact about someone
//!   else's service, read from the endpoint's own `/models` (§10.5 keeps no
//!   table, so a catalogue cannot invent one either); a descriptor that cannot
//!   ask does not quote, and the run is then *unpriced* rather than free;
//! * the model is not checked against a listing, so the status never says
//!   "typed by hand" — the OpenCode kinds compare against their catalogue file
//!   instead, which is a local read.

use silk_models::endpoint::{normalise_base_url, provider_for};
use silk_models::{ModelHandle, ToolSupport};

use crate::kernel::{NodeError, PortValues};

use super::controls;
use super::model_wire::{self, thousands};

/// The rows a remote model node reads off its ports.
#[derive(Clone, Debug, PartialEq)]
pub struct Rows {
    /// The preset key; `custom` for anything unknown.
    pub key: String,
    /// The base URL, trimmed; `""` when the node has none to use yet.
    pub base_url: String,
    /// The credential's *name*, never its value (D22).
    pub credential: String,
    /// The model's own name.
    pub model: String,
    /// The window the node was told to use; `0` is unknown.
    pub context_length: i64,
    /// The ceiling the node knows; `0` clamps nothing.
    pub context_max: i64,
    /// Whether the model takes a `tools` field, as a person answered it.
    pub supports_tools: bool,
    /// Whether the model reads pictures.
    pub pictures: Pictures,
}

/// A person's answer to "does this model read pictures?".
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Pictures {
    /// Go by the model's name.
    #[default]
    Auto,
    Yes,
    No,
}

impl Pictures {
    /// The answer on the `pictures` port; anything unknown is "go by the name".
    pub fn read(inputs: &PortValues) -> Result<Self, NodeError> {
        Ok(match controls::text_trimmed(inputs, "pictures", "auto")?.to_lowercase().as_str() {
            "yes" => Pictures::Yes,
            "no" => Pictures::No,
            _ => Pictures::Auto,
        })
    }
}

impl Rows {
    /// The rows of a `silk.model_endpoint` node: a preset, a typed URL and a
    /// credential name, plus the picker's three answers.
    pub fn read(inputs: &PortValues) -> Result<Self, NodeError> {
        Ok(Rows {
            key: customise(&controls::text_trimmed(inputs, "provider", "custom")?),
            base_url: controls::text_trimmed(inputs, "base_url", "")?,
            credential: controls::text_trimmed(inputs, "credential", "")?,
            model: controls::text_trimmed(inputs, "model", "")?,
            context_length: controls::int(inputs, "context_length", 0)?,
            context_max: controls::int(inputs, "context_max", 0)?,
            supports_tools: controls::flag(inputs, "supports_tools", false)?,
            pictures: Pictures::read(inputs)?,
        })
    }

    /// The rows of an OpenCode node: the plan *is* the URL and the catalogue is
    /// the ceiling, so only four ports are read.
    pub fn read_plan(
        inputs: &PortValues,
        key: &str,
        base_url: &str,
        context_max: i64,
    ) -> Result<Self, NodeError> {
        Ok(Rows {
            key: key.to_string(),
            base_url: base_url.to_string(),
            credential: controls::text_trimmed(inputs, "credential", "")?,
            model: controls::text_trimmed(inputs, "model", "")?,
            context_length: controls::int(inputs, "context_length", 0)?,
            context_max,
            supports_tools: controls::flag(inputs, "supports_tools", false)?,
            pictures: Pictures::read(inputs)?,
        })
    }

    /// Whether pictures are sent to this model.
    pub fn reads_pictures(&self) -> bool {
        match self.pictures {
            Pictures::Yes => true,
            Pictures::No => false,
            Pictures::Auto => silk_models::client::reads_pictures(&self.model),
        }
    }

    /// The window to build the handle with: the value, reduced to the ceiling
    /// when the node knows one.
    pub fn window(&self) -> i64 {
        if self.context_max > 0 && self.context_length > self.context_max {
            self.context_max
        } else {
            self.context_length
        }
    }

    /// The handle for these rows, or `None` when there is nothing to run.
    ///
    /// Only known facts reach it: a `0` window stays `0`, which is the type's
    /// own "unknown", because an unknown window is not a small one (D25); an
    /// unticked tools box stays `ToolSupport::None`, because unticked is not an
    /// answer; and no price is quoted, because none was asked for (§10.5).
    pub fn handle(&self) -> Option<ModelHandle> {
        if self.base_url.trim().is_empty() || self.model.is_empty() {
            return None;
        }
        let mut handle = model_wire::endpoint(&self.key, &self.base_url, &self.model);
        if self.window() > 0 {
            handle.context_len = u32::try_from(self.window()).unwrap_or(u32::MAX);
        }
        if self.supports_tools {
            handle.capabilities.tools = ToolSupport::Native;
        }
        handle.capabilities.vision = self.reads_pictures();
        Some(handle)
    }

    /// What to say when there is no handle: the line that names the fix.
    ///
    /// Two different problems: a node with no URL has been wired to nothing (or
    /// is still on `custom`), and a node with a URL and no model has a list to
    /// pick from — or, with an empty catalogue, a Refresh to press.
    pub fn empty_note(&self, has_catalogue: bool) -> String {
        if self.base_url.trim().is_empty() {
            return self.missing_url_note();
        }
        if has_catalogue {
            "Pick a model.".to_string()
        } else {
            "No models yet: press Refresh.".to_string()
        }
    }

    /// A node with no URL says its provider's own note, or names the fix.
    pub fn missing_url_note(&self) -> String {
        super::endpoint::note_or_no_url(provider_for(&self.key).note)
    }

    /// `<label> → <url>  ·  key <note>  ·  context …  ·  native tools` — the
    /// facts a person checks, and no request behind it.
    ///
    /// Python's `_status` minus the listing count. The window and the tool
    /// answer appear only when they are known: "unknown" is an answer, and a
    /// `0` printed for it is a lie (D25).
    pub fn status_line(&self) -> String {
        let url = normalise_base_url(&self.base_url);
        let mut parts = vec![format!("Connected: {} @ {url}", self.model)];
        if !self.credential.is_empty() {
            // That it resolved is provable — a request goes through with it.
            // The value is not printed, here or anywhere (D22).
            parts.push(format!("key '{}' ✓", self.credential));
        }
        if self.window() > 0 {
            parts.push(format!("context {}", thousands(self.window())));
        }
        if self.supports_tools {
            parts.push("native tools".to_string());
        }
        if self.reads_pictures() {
            parts.push("reads pictures".to_string());
        }
        parts.join("  ·  ")
    }
}

/// A provider key lower-cased, with `custom` for blank — Python's
/// `provider_for` case rule, applied once so no caller has to remember it.
pub fn customise(key: &str) -> String {
    super::endpoint::provider_key(key)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn model_endpoint() -> Rows {
        Rows {
            key: "openrouter".into(),
            base_url: "https://openrouter.ai/api/v1".into(),
            credential: "OPENROUTER_API_KEY".into(),
            model: "openai/gpt-4o".into(),
            context_length: 0,
            context_max: 0,
            supports_tools: false,
            pictures: Pictures::Auto,
        }
    }

    #[test]
    fn a_wired_value_above_the_ceiling_is_reduced_to_it() {
        let mut rows = model_endpoint();
        rows.context_length = 131_072;
        rows.context_max = 65_536;
        assert_eq!(rows.window(), 65_536);
        assert_eq!(rows.handle().unwrap().context_len, 65_536);
        // An unknown ceiling clamps nothing (Python's `clamp_length`, 0 = ask).
        rows.context_max = 0;
        assert_eq!(rows.window(), 131_072);
        // And a value under the ceiling is left alone.
        rows.context_length = 4096;
        rows.context_max = 65_536;
        assert_eq!(rows.window(), 4096);
    }

    #[test]
    fn only_known_facts_reach_the_handle() {
        let handle = model_endpoint().handle().unwrap();
        assert_eq!(handle.endpoint_spec().unwrap().api, silk_models::endpoint::Api::OpenAi);
        assert_eq!(handle.context_len, 0, "0 is unknown, not a window");
        assert_eq!(handle.capabilities.tools, ToolSupport::None, "unticked is not an answer");
        assert_eq!(handle.pricing, None, "nothing was asked, so nothing is quoted");

        let rows = Rows { context_length: 8192, supports_tools: true, ..model_endpoint() };
        let handle = rows.handle().unwrap();
        assert_eq!(handle.context_len, 8192);
        assert_eq!(handle.capabilities.tools, ToolSupport::Native);
        assert_eq!(model_wire::to_value(&handle)["context_len"], json!(8192));
    }

    #[test]
    fn no_url_or_no_model_is_no_handle() {
        assert!(Rows { base_url: String::new(), ..model_endpoint() }.handle().is_none());
        assert!(Rows { model: String::new(), ..model_endpoint() }.handle().is_none());
    }

    #[test]
    fn the_status_line_names_the_model_the_url_the_key_and_the_known_facts() {
        let rows = Rows { context_length: 128_000, supports_tools: true, ..model_endpoint() };
        assert_eq!(
            rows.status_line(),
            "Connected: openai/gpt-4o @ https://openrouter.ai/api/v1  ·  key \
             'OPENROUTER_API_KEY' ✓  ·  context 128,000  ·  native tools  ·  \
             reads pictures"
        );
        // A local server with no key and no facts past the model.
        let local = Rows {
            key: "lmstudio".into(),
            base_url: "http://localhost:1234".into(),
            credential: String::new(),
            model: "m".into(),
            context_length: 0,
            context_max: 0,
            supports_tools: false,
            pictures: Pictures::Auto,
        };
        assert_eq!(local.status_line(), "Connected: m @ http://localhost:1234/v1");
    }

    #[test]
    fn a_person_has_the_last_word_on_pictures() {
        let rows = |model: &str, pictures| Rows { model: model.into(), pictures, ..model_endpoint() };
        assert!(rows("openai/gpt-4o", Pictures::Auto).handle().unwrap().capabilities.vision);
        assert!(!rows("openai/gpt-4o", Pictures::No).handle().unwrap().capabilities.vision);
        assert!(!rows("my-model", Pictures::Auto).handle().unwrap().capabilities.vision);
        assert!(rows("my-model", Pictures::Yes).handle().unwrap().capabilities.vision);
    }

    #[test]
    fn an_empty_row_set_names_the_thing_to_change() {
        let no_url = Rows { base_url: String::new(), ..model_endpoint() };
        assert_eq!(
            no_url.empty_note(false),
            "Hosted, many models, one key. Requests cost money, so the model name is worth \
             reading twice."
        );
        let no_model = Rows { model: String::new(), ..model_endpoint() };
        assert_eq!(no_model.empty_note(true), "Pick a model.");
        assert_eq!(no_model.empty_note(false), "No models yet: press Refresh.");
    }

    #[test]
    fn a_provider_key_is_lower_cased_and_blank_is_custom() {
        assert_eq!(customise("OpenRouter"), "openrouter");
        assert_eq!(customise("   "), "custom");
        assert_eq!(customise(""), "custom");
        assert_eq!(customise("opencode_go"), "opencode-go");
    }
}
