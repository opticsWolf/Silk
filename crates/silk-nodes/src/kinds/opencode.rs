// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.opencode_zen` and `silk.opencode_go` (§15.1 rows 20–21):
//! `SilkOpenCodeZenNode` and `SilkOpenCodeGoNode`, form **D** — a declaration
//! and a kernel each, no renderer.
//!
//! Two V6 classes, one body of logic: Python's `_OpenCodeEndpointBase` holds
//! everything and each subclass names its catalogue (`opencode`, `opencode-go`),
//! so that is the shape here too — one [`OpenCodeKernel`], two thin kernels that
//! differ only in their [`Plan`], two declarations.
//!
//! ## Why a plan rather than a preset
//!
//! The generic Endpoint node lets a person type any URL. These two do not: the
//! base URL belongs to the plan, and what a person chooses is the *model*, from
//! a list the plan publishes. That list is the catalogues' job in `silk-models`
//! — a JSON file per provider under `~/.weave/silk/model_catalogs`, filled from
//! the plan's `/models` and annotated from models.dev — so a dropdown works on
//! a train and a graph does not need a network round trip to open.
//!
//! Reading that file is a local read, and it is what makes the whole kind
//! portable without a request: the window comes from the catalogue, the ceiling
//! that the slider is clamped to comes from the catalogue, and `catalog_status`
//! says how old it is. The refresh itself (two HTTP requests and a write) is
//! the renderer's button through `silk_models::catalog::refresh`, not a
//! kernel's.
//!
//! ## What differs from Python
//!
//! * **No listing on compute.** §5.1's rule for this port: config only. Python's
//!   `connect()` asked `/models` every time; here the handle is composed from the
//!   controls and the catalogue file. A model the catalogue does not list is
//!   still usable — it is what "editable dropdown" means — and the status says
//!   so.
//! * **No price from the catalogue.** `silk-models`' `CatalogModel` carries no
//!   cost, on purpose (§10.5: a stale price table is worse than none, so a price
//!   is only ever the provider's own quote). Python put models.dev's per-million
//!   numbers on the handle for a metered plan; the handle here carries no
//!   `pricing`, and the run is *unpriced* rather than confidently mispriced.
//! * **`catalog_status` is `silk-models`' sentence** rather than Python's
//!   `N models · refreshed 29 days ago · source`, because the age is computed
//!   there (`ModelCatalog::describe`). The count, the known windows and the
//!   fetch time are all still in it.

use std::path::PathBuf;

use serde_json::{json, Value};

use silk_models::catalog::{catalog_for, default_catalog_dir, CatalogMeta, ModelCatalog};

use crate::kernel::{NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::migrate::opencode as migrate;
use crate::registry::KindEntry;

use super::parse_declaration;
use super::remote_model::Rows;

/// `silk.opencode_zen`'s declaration (`declarations/silk.opencode_zen.json`).
pub const ZEN_DECLARATION: &str = include_str!("../../declarations/silk.opencode_zen.json");

/// `silk.opencode_go`'s declaration (`declarations/silk.opencode_go.json`).
pub const GO_DECLARATION: &str = include_str!("../../declarations/silk.opencode_go.json");

/// `silk.opencode_zen`'s registry entry.
pub const ZEN_ENTRY: KindEntry = KindEntry {
    id: "silk.opencode_zen",
    declaration: ZEN_DECLARATION,
    make: new_zen,
    migrate: zen_state,
    supersedes: &["SilkOpenCodeZenNode"],
    dropped_ports: &[],
    renamed_ports: &[],
};

/// `silk.opencode_go`'s registry entry.
pub const GO_ENTRY: KindEntry = KindEntry {
    id: "silk.opencode_go",
    declaration: GO_DECLARATION,
    make: new_go,
    migrate: go_state,
    supersedes: &["SilkOpenCodeGoNode"],
    dropped_ports: &[],
    renamed_ports: &[],
};

/// A new `silk.opencode_zen` kernel.
pub fn new_zen() -> Box<dyn SilkKernel> {
    Box::new(OpenCodeZenKernel(OpenCodeKernel::new(&Plan::ZEN)))
}

/// A new `silk.opencode_go` kernel.
pub fn new_go() -> Box<dyn SilkKernel> {
    Box::new(OpenCodeGoKernel(OpenCodeKernel::new(&Plan::GO)))
}

/// §18's V6 migration for `silk.opencode_zen`, in `migrate::opencode`.
pub fn zen_state(from_version: u32, state: Value) -> Value {
    migrate::migrate_state(Plan::ZEN.key, from_version, &state)
}

/// §18's V6 migration for `silk.opencode_go`, in `migrate::opencode`.
pub fn go_state(from_version: u32, state: Value) -> Value {
    migrate::migrate_state(Plan::GO.key, from_version, &state)
}

/// One OpenCode plan: what the two kinds differ in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    /// The catalogue key, which is also the handle's `provider`.
    pub key: &'static str,
    /// The declaration this plan's kind publishes.
    pub declaration: &'static str,
}

impl Plan {
    /// OpenCode Zen: pay as you go.
    pub const ZEN: Plan = Plan { key: "opencode", declaration: ZEN_DECLARATION };
    /// OpenCode Go: the subscription plan.
    pub const GO: Plan = Plan { key: "opencode-go", declaration: GO_DECLARATION };

    /// The catalogue this plan keeps its models in (`silk-models` owns it).
    pub fn catalog(&self) -> &'static CatalogMeta {
        catalog_for(self.key).expect("every plan is a catalogue silk-models knows")
    }

    /// The base URL the plan serves.
    pub fn base_url(&self) -> &'static str {
        self.catalog().base_url
    }

    /// The name a status line calls this plan.
    pub fn label(&self) -> &'static str {
        self.catalog().label
    }
}

/// The `silk.opencode_zen` kernel: a plan, and where its catalogue lives.
#[derive(Debug)]
pub struct OpenCodeZenKernel(pub OpenCodeKernel);

impl SilkKernel for OpenCodeZenKernel {
    fn declaration() -> Value {
        parse_declaration(ZEN_DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        self.0.compute(inputs, cx)
    }
}

/// The `silk.opencode_go` kernel: the same body, the subscription plan.
#[derive(Debug)]
pub struct OpenCodeGoKernel(pub OpenCodeKernel);

impl SilkKernel for OpenCodeGoKernel {
    fn declaration() -> Value {
        parse_declaration(GO_DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        self.0.compute(inputs, cx)
    }
}

/// What the two OpenCode kinds actually do, once.
#[derive(Debug)]
pub struct OpenCodeKernel {
    plan: &'static Plan,
    /// Where the catalogue file is, when a caller pinned it (tests, and a
    /// `silk-cli` run that keeps its state somewhere else). `None` resolves it
    /// from the runtime, then from `silk-models`' per-user default.
    catalog_dir: Option<PathBuf>,
}

impl OpenCodeKernel {
    /// A kernel for *plan*, reading the catalogue from the usual place.
    pub fn new(plan: &'static Plan) -> Self {
        OpenCodeKernel { plan, catalog_dir: None }
    }

    /// A kernel pinned to *dir*, so a test reads a catalogue it wrote.
    #[must_use]
    pub fn at(plan: &'static Plan, dir: impl Into<PathBuf>) -> Self {
        OpenCodeKernel { plan, catalog_dir: Some(dir.into()) }
    }

    /// The plan this kernel serves.
    pub fn plan(&self) -> &'static Plan {
        self.plan
    }

    /// The catalogue: a local file read, and never an error — a missing cache
    /// is the ordinary first run.
    fn catalog(&self, cx: &SilkCx<'_>) -> ModelCatalog {
        let dir = self
            .catalog_dir
            .clone()
            .or_else(|| cx.runtime().map(|runtime| runtime.config.root.join("model_catalogs")))
            .unwrap_or_else(default_catalog_dir);
        ModelCatalog::load(&dir, self.plan.key)
    }

    /// One evaluation.
    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let catalog = self.catalog(cx);
        let model = super::controls::text_trimmed(inputs, "model", "")?;
        let ceiling = catalog
            .models
            .get(&model)
            .and_then(|entry| entry.context_length)
            .unwrap_or(0);
        let rows = Rows::read_plan(inputs, self.plan.key, self.plan.base_url(), as_int(ceiling))?;

        // The two labels Python kept beside the model, from the same catalogue.
        let window = rows.window();
        cx.display("context_label", json!(context_label(window, rows.context_max)));
        cx.display("catalog_status", json!(catalog_status(&catalog)));

        let Some(handle) = rows.handle() else {
            let note = rows.empty_note(!catalog.models.is_empty());
            cx.display("status", json!(note));
            return Ok(Outputs::new().with("model_obj", Value::Null));
        };
        cx.display("status", json!(self.status_line(&rows, &catalog, &model)));
        Ok(Outputs::new().with("model_obj", handle.to_value()))
    }

    /// The status line: `Rows`' facts, plus the two things only a catalogue can
    /// say — that it does not list this model, and that it documents it on a
    /// wire format other than `/chat/completions`.
    fn status_line(&self, rows: &Rows, catalog: &ModelCatalog, model: &str) -> String {
        let mut status = rows.status_line();
        match catalog.models.get(model) {
            Some(entry) => {
                let api = entry.api.as_deref().unwrap_or("chat");
                if api != "chat" {
                    status.push_str(&format!(
                        "  ·  ⚠ OpenCode documents this model on /{api}; Silk sends \
                         /chat/completions, which may be refused"
                    ));
                }
            }
            None if !catalog.models.is_empty() => {
                status.push_str("  ·  not in the catalogue (typed by hand)");
            }
            None => {}
        }
        status
    }
}

/// A `u64` window as the `i64` a port carries; a value past `i64::MAX` is not a
/// window any server offers, and clamping is honest about that.
fn as_int(value: u64) -> i64 {
    i64::try_from(value).unwrap_or(i64::MAX)
}

/// Python's `_tokens`: `1M`, `128k`, `1,048,576`, or `unknown`.
pub fn tokens(value: i64) -> String {
    if value <= 0 {
        return "unknown".to_string();
    }
    if value >= 1_048_576 && value % 1_048_576 == 0 {
        return format!("{}M", value / 1_048_576);
    }
    if value >= 1024 && value % 1024 == 0 {
        return format!("{}k", value / 1024);
    }
    super::model_wire::thousands(value)
}

/// Python's `_push_context_label`: what the slider is holding, against what the
/// catalogue says the model can hold.
pub fn context_label(value: i64, maximum: i64) -> String {
    if maximum <= 0 {
        return tokens(value);
    }
    if value >= maximum {
        return format!("{} (max)", tokens(value));
    }
    format!("{} / {}", tokens(value), tokens(maximum))
}

/// Python's `_push_catalog_status`, in the catalogue's own words.
pub fn catalog_status(catalog: &ModelCatalog) -> String {
    if catalog.models.is_empty() {
        return "No catalogue yet: press Refresh.".to_string();
    }
    catalog.describe()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sinks::RecordingSink;

    /// A catalogue file a test owns, in the shape `silk-models` writes.
    fn catalog_dir(models: &[(&str, u64, &str)]) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        let mut map = serde_json::Map::new();
        for (id, window, api) in models {
            map.insert(
                (*id).to_string(),
                json!({"id": id, "context_length": window, "api": api}),
            );
        }
        let catalog = json!({
            "version": 1,
            "provider": "opencode",
            "fetched_at": "2026-11-01T09:00:00Z",
            "models": Value::Object(map),
            "overrides": {},
        });
        std::fs::write(
            dir.path().join("opencode.json"),
            serde_json::to_string_pretty(&catalog).unwrap(),
        )
        .unwrap();
        dir
    }

    fn compute(kernel: &mut OpenCodeKernel, inputs: PortValues) -> (Value, RecordingSink) {
        let mut sink = RecordingSink::new();
        let value = {
            let mut cx = SilkCx::detached("uid-opencode", &mut sink);
            kernel
                .compute(&inputs, &mut cx)
                .expect("the four ports are text, integers and booleans")
                .get("model_obj")
                .cloned()
                .expect("model_obj is always produced")
        };
        (value, sink)
    }

    #[test]
    fn a_catalogue_model_becomes_a_handle_carrying_its_window() {
        let dir = catalog_dir(&[("beam-free", 1_048_576, "chat")]);
        let mut kernel = OpenCodeKernel::at(&Plan::ZEN, dir.path());
        let (value, sink) = compute(
            &mut kernel,
            PortValues::new()
                .with("model", "beam-free")
                .with("context_length", 65_536)
                .with("credential", "OPENCODE_API_KEY")
                .with("supports_tools", true),
        );
        assert_eq!(value["backend"], "openai");
        assert_eq!(value["provider"], "opencode");
        assert_eq!(value["model"], "beam-free");
        assert_eq!(value["base_url"], "https://opencode.ai/zen/v1");
        assert_eq!(value["context_length"], json!(65_536));
        assert_eq!(value["supports_tools"], json!(true));
        assert_eq!(
            sink.last_display("status").and_then(Value::as_str),
            Some(
                "Connected: beam-free @ https://opencode.ai/zen/v1  ·  key 'OPENCODE_API_KEY' ✓  \
                 ·  context 65,536  ·  native tools"
            )
        );
        assert_eq!(
            sink.last_display("context_label").and_then(Value::as_str),
            Some("64k / 1M"),
            "the slider's value against the catalogue's maximum"
        );
        assert!(sink
            .last_display("catalog_status")
            .and_then(Value::as_str)
            .is_some_and(|text| text.starts_with("opencode: 1 model(s)")));
    }

    #[test]
    fn a_wired_window_above_the_catalogue_is_reduced_to_it() {
        let dir = catalog_dir(&[("m", 32_768, "chat")]);
        let mut kernel = OpenCodeKernel::at(&Plan::ZEN, dir.path());
        let (value, _sink) =
            compute(&mut kernel, PortValues::new().with("model", "m").with("context_length", 131_072));
        assert_eq!(value["context_length"], json!(32_768));
    }

    #[test]
    fn an_empty_model_says_pick_one_when_the_catalogue_has_rows() {
        let dir = catalog_dir(&[("m", 32_768, "chat")]);
        let mut kernel = OpenCodeKernel::at(&Plan::ZEN, dir.path());
        let (value, sink) = compute(&mut kernel, PortValues::new());
        assert!(value.is_null());
        assert_eq!(sink.last_display("status").and_then(Value::as_str), Some("Pick a model."));
    }

    #[test]
    fn an_empty_catalogue_asks_for_a_refresh_instead() {
        let dir = tempfile::tempdir().unwrap();
        let mut kernel = OpenCodeKernel::at(&Plan::GO, dir.path());
        let (value, sink) = compute(&mut kernel, PortValues::new());
        assert!(value.is_null());
        assert_eq!(
            sink.last_display("status").and_then(Value::as_str),
            Some("No models yet: press Refresh.")
        );
        assert_eq!(
            sink.last_display("catalog_status").and_then(Value::as_str),
            Some("No catalogue yet: press Refresh.")
        );
        assert_eq!(
            sink.last_display("context_label").and_then(Value::as_str),
            Some("unknown")
        );
    }

    #[test]
    fn a_model_the_catalogue_does_not_list_is_still_usable_and_says_so() {
        let dir = catalog_dir(&[("m", 32_768, "chat")]);
        let mut kernel = OpenCodeKernel::at(&Plan::ZEN, dir.path());
        let (value, sink) = compute(&mut kernel, PortValues::new().with("model", "brand-new"));
        assert_eq!(value["model"], "brand-new");
        assert!(sink
            .last_display("status")
            .and_then(Value::as_str)
            .is_some_and(|text| text.ends_with("not in the catalogue (typed by hand)")));
        assert!(value.get("context_length").is_none(), "unknown is absent, not zero");
    }

    #[test]
    fn a_model_documented_on_another_route_is_flagged() {
        let dir = catalog_dir(&[("claude-haiku-5-5", 200_000, "messages")]);
        let mut kernel = OpenCodeKernel::at(&Plan::ZEN, dir.path());
        let (_value, sink) = compute(&mut kernel, PortValues::new().with("model", "claude-haiku-5-5"));
        let status = sink.last_display("status").and_then(Value::as_str).unwrap_or("");
        assert!(status.contains("OpenCode documents this model on /messages"), "{status}");
        assert!(status.contains("which may be refused"), "{status}");
    }

    #[test]
    fn the_go_plan_serves_its_own_url_and_provider() {
        let dir = catalog_dir(&[("muse-spark-1.3-contributor", 1_048_576, "chat")]);
        let mut kernel = OpenCodeKernel::at(&Plan::GO, dir.path());
        let (value, _sink) = compute(
            &mut kernel,
            PortValues::new()
                .with("model", "muse-spark-1.3-contributor")
                .with("context_length", 1_048_576)
                .with("credential", "OPENCODE_API_KEY")
                .with("supports_tools", true),
        );
        assert_eq!(value["provider"], "opencode-go");
        assert_eq!(value["base_url"], "https://opencode.ai/zen/go/v1");
    }

    #[test]
    fn the_labels_are_pythons_spellings() {
        assert_eq!(tokens(0), "unknown");
        assert_eq!(tokens(1_048_576), "1M");
        assert_eq!(tokens(2_097_152), "2M");
        assert_eq!(tokens(131_072), "128k");
        assert_eq!(tokens(4096), "4k");
        assert_eq!(tokens(200_000), "200,000");
        assert_eq!(context_label(0, 0), "unknown");
        assert_eq!(context_label(4096, 0), "4k");
        assert_eq!(context_label(1_048_576, 1_048_576), "1M (max)");
        assert_eq!(context_label(4096, 32_768), "4k / 32k");
    }

    #[test]
    fn the_two_declarations_name_their_own_class() {
        let zen = OpenCodeZenKernel::declaration();
        let go = OpenCodeGoKernel::declaration();
        assert_eq!(zen["kind"], "silk.opencode_zen");
        assert_eq!(zen["meta"]["supersedes"][0], "SilkOpenCodeZenNode");
        assert_eq!(go["kind"], "silk.opencode_go");
        assert_eq!(go["meta"]["supersedes"][0], "SilkOpenCodeGoNode");
        assert_eq!(zen["state"]["api"], 2);
    }
}
