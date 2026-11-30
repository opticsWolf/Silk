// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Model catalogues (SILK_RUST_PLAN §10.5, Python `model_catalog.py`).
//!
//! The generic endpoint asks `/models` on every connect and takes the
//! context length on trust or not at all. For a provider Silk knows by name
//! that is both too much and too little:
//!
//! * **Too much**, because the list changes a few times a month, not per
//!   keystroke. A dropdown that needs a network round trip before it can
//!   show anything is empty on a train. So the list is kept in a JSON file
//!   the node reads when it opens, and refreshed when someone presses the
//!   button.
//! * **Too little**, because a gateway's `/v1/models` is the bare OpenAI
//!   shape and says nothing about context windows. The window comes from
//!   `models.dev`, the open catalogue those gateways are built on. The
//!   endpoint stays the authority on *which* models exist (it is what the
//!   key can actually reach); models.dev only annotates them.
//!
//! The file also holds what a person chose: a context length held below the
//! model's maximum is stored per model, so it survives a refresh, a restart
//! and a different graph using the same model.
//!
//! Fallbacks, in order — endpoint and models.dev both answer: the endpoint's
//! list, annotated; only models.dev: its list, so the dropdown is useful
//! before a key is set; only the endpoint: its list with every window
//! unknown, and *said* to be unknown (D25); neither: the refresh fails and
//! the file on disk is left exactly as it was.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value as J;

/// The catalogue file format. Bump when the shape changes.
pub const CACHE_VERSION: u32 = 1;

/// models.dev's whole catalogue: every provider, one JSON document.
pub const MODELS_DEV_URL: &str = "https://models.dev/api.json";

/// One provider Silk knows by name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CatalogMeta {
    /// The cache-file stem, and the handle's `provider`.
    pub key: &'static str,
    pub label: &'static str,
    pub base_url: &'static str,
    /// The provider's key in models.dev's catalogue.
    pub models_dev_id: &'static str,
    /// The usual credential *name* (D22).
    pub credential: &'static str,
    /// Whether requests are billed per token.
    pub metered: bool,
    pub note: &'static str,
}

/// The providers known by name. Both are OpenCode plans, because those are
/// the ones whose `/models` says nothing about windows.
pub const CATALOGS: [CatalogMeta; 2] = [
    CatalogMeta {
        key: "opencode",
        label: "OpenCode Zen",
        base_url: "https://opencode.ai/zen/v1",
        models_dev_id: "opencode",
        credential: "OPENCODE_API_KEY",
        metered: true,
        note: "Pay as you go; the model name is worth reading twice.",
    },
    CatalogMeta {
        key: "opencode-go",
        label: "OpenCode Go",
        base_url: "https://opencode.ai/zen/go/v1",
        models_dev_id: "opencode-go",
        credential: "OPENCODE_API_KEY",
        metered: false,
        note: "Subscription: usage limits, not a per-token bill.",
    },
];

/// The preset called `key`, if Silk knows it by name.
pub fn catalog_for(key: &str) -> Option<&'static CatalogMeta> {
    let key = key.trim().to_ascii_lowercase();
    CATALOGS.iter().find(|c| c.key == key)
}

/// One model in a catalogue.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CatalogModel {
    pub id: String,
    /// The advertised maximum. `None` is *unknown*, never a guess (D25).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_length: Option<u64>,
    /// Other names the provider accepts for it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aliases: Vec<String>,
    /// The wire format the provider documents (`chat`, `messages`, `gemini`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api: Option<String>,
}

/// One provider's catalogue, on disk.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelCatalog {
    pub version: u32,
    pub provider: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fetched_at: Option<String>,
    #[serde(default)]
    pub models: BTreeMap<String, CatalogModel>,
    /// The window a person chose, which wins over the advertised maximum.
    #[serde(default)]
    pub overrides: BTreeMap<String, u64>,
}

impl ModelCatalog {
    pub fn empty(provider: &str) -> Self {
        ModelCatalog {
            version: CACHE_VERSION,
            provider: provider.to_string(),
            fetched_at: None,
            models: BTreeMap::new(),
            overrides: BTreeMap::new(),
        }
    }

    /// `<dir>/<provider>.json`.
    pub fn path_for(dir: &Path, provider: &str) -> PathBuf {
        dir.join(format!("{provider}.json"))
    }

    /// Read a catalogue, or an empty one when the file is missing or from an
    /// older format. Never an error: a missing cache is the ordinary first
    /// run.
    pub fn load(dir: &Path, provider: &str) -> Self {
        let path = Self::path_for(dir, provider);
        let Ok(text) = std::fs::read_to_string(path) else {
            return ModelCatalog::empty(provider);
        };
        match serde_json::from_str::<ModelCatalog>(&text) {
            Ok(catalog) if catalog.version == CACHE_VERSION => catalog,
            // An older file still holds the person's choices, which are
            // worth more than the model list it also holds.
            Ok(catalog) => ModelCatalog {
                version: CACHE_VERSION,
                models: BTreeMap::new(),
                overrides: catalog.overrides,
                ..ModelCatalog::empty(provider)
            },
            Err(_) => ModelCatalog::empty(provider),
        }
    }

    /// Write the catalogue, atomically: a reader never sees half a file.
    pub fn save(&self, dir: &Path) -> std::io::Result<PathBuf> {
        std::fs::create_dir_all(dir)?;
        let path = Self::path_for(dir, &self.provider);
        let temporary = path.with_extension("json.tmp");
        let text = serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".into());
        std::fs::write(&temporary, text)?;
        std::fs::rename(&temporary, &path)?;
        Ok(path)
    }

    /// The window to use for a model: the person's choice first, then the
    /// advertised one.
    pub fn context_for(&self, model: &str) -> Option<u64> {
        if let Some(chosen) = self.overrides.get(model) {
            return Some(*chosen);
        }
        self.models.get(model).and_then(|m| m.context_length)
    }

    /// Hold a model's window below its maximum. A zero removes the
    /// override.
    pub fn set_override(&mut self, model: &str, context_length: u64) {
        if context_length == 0 {
            self.overrides.remove(model);
        } else {
            self.overrides.insert(model.to_string(), context_length);
        }
    }

    /// Take the model list from an endpoint's `/models`, keeping what
    /// models.dev already said about windows.
    pub fn merge_endpoint(&mut self, models: &BTreeMap<String, J>) {
        let mut merged = BTreeMap::new();
        for (id, entry) in models {
            let window = entry
                .get("context_length")
                .or_else(|| entry.get("context_window"))
                .and_then(|v| v.as_u64())
                .or_else(|| self.models.get(id).and_then(|m| m.context_length));
            // The endpoint answers chat; whether it can render `tools` is
            // decided by the capabilities, not by guessing from this list.
            let api =
                entry.get("supported_parameters").and_then(|p| p.as_array()).map(|_| "chat".to_string());
            merged.insert(
                id.clone(),
                CatalogModel {
                    id: id.clone(),
                    context_length: window,
                    aliases: self.models.get(id).map(|m| m.aliases.clone()).unwrap_or_default(),
                    api,
                },
            );
        }
        self.models = merged;
    }

    /// Annotate with models.dev: windows, and the wire format where it
    /// differs.
    pub fn merge_models_dev(&mut self, document: &J, provider_id: &str) {
        let Some(provider) = document.get(provider_id).and_then(|p| p.get("models")) else {
            return;
        };
        let Some(rows) = provider.as_object() else { return };
        let mut merged = self.models.clone();
        for (id, entry) in rows {
            let window = entry.get("limit").and_then(|l| l.get("context")).and_then(|c| c.as_u64());
            let api = entry.get("npm").and_then(|n| n.as_str()).map(|npm| match npm {
                "@ai-sdk/anthropic" => "messages",
                "@ai-sdk/google" => "gemini",
                _ => "chat",
            });
            match merged.get_mut(id) {
                Some(model) => {
                    if model.context_length.is_none() {
                        model.context_length = window;
                    }
                    if model.api.is_none() {
                        model.api = api.map(|a| a.to_string());
                    }
                }
                None => {
                    merged.insert(
                        id.clone(),
                        CatalogModel {
                            id: id.clone(),
                            context_length: window,
                            aliases: Vec::new(),
                            api: api.map(|a| a.to_string()),
                        },
                    );
                }
            }
        }
        self.models = merged;
    }

    /// The ids in display order.
    pub fn ids(&self) -> Vec<String> {
        self.models.keys().cloned().collect()
    }

    /// One line a person can read the state from.
    pub fn describe(&self) -> String {
        let known_windows = self.models.values().filter(|m| m.context_length.is_some()).count();
        format!(
            "{}: {} model(s), {} with a known window, {} override(s){}",
            self.provider,
            self.models.len(),
            known_windows,
            self.overrides.len(),
            match &self.fetched_at {
                Some(when) => format!(", fetched {when}"),
                None => ", never refreshed".into(),
            }
        )
    }
}

/// Fetch everything a catalogue needs and merge it. The endpoint is asked
/// with the caller's headers; models.dev needs none.
///
/// Nothing is written here: the caller saves the result, so a failed refresh
/// leaves the file on disk as it was.
pub async fn refresh(
    http: &reqwest::Client,
    meta: &CatalogMeta,
    headers: &BTreeMap<String, String>,
    endpoint: &mut ModelCatalog,
) -> Result<ModelCatalog, String> {
    let mut catalog = endpoint.clone();
    let mut any = false;
    let mut errors: Vec<String> = Vec::new();

    match crate::endpoint::list_model_specs(http, meta.base_url, headers, std::time::Duration::from_secs(20))
        .await
    {
        Ok(models) if !models.is_empty() => {
            catalog.merge_endpoint(&models);
            any = true;
        }
        Ok(_) => errors.push(format!("{} lists no models", meta.base_url)),
        Err(error) => errors.push(error),
    }

    let response = http.get(MODELS_DEV_URL).timeout(std::time::Duration::from_secs(30)).send().await;
    match response {
        Ok(response) if response.status().is_success() => match response.json::<J>().await {
            Ok(document) => {
                catalog.merge_models_dev(&document, meta.models_dev_id);
                any = true;
            }
            Err(error) => errors.push(format!("models.dev did not answer with JSON: {error}")),
        },
        Ok(response) => errors.push(format!("models.dev answered {}", response.status().as_u16())),
        Err(error) => errors.push(format!("could not reach models.dev: {error}")),
    }

    if !any {
        return Err(if errors.is_empty() {
            "no catalogue source answered".to_string()
        } else {
            errors.join("; ")
        });
    }
    catalog.fetched_at = Some(now_iso());
    Ok(catalog)
}

fn now_iso() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true)
}

/// Where catalogues live. Beside `secrets.json` on purpose: both are
/// per-user facts about providers, and neither belongs in a graph.
pub fn default_catalog_dir() -> PathBuf {
    let home = std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(PathBuf::from)
        .unwrap_or_default();
    home.join(".weave").join("silk").join("model_catalogs")
}

/// The shipped table of well-known models: aliases, windows and what an
/// endpoint cannot tell us. Small on purpose — a stale price table is worse
/// than none (§10.5), so prices are only here where the provider publishes
/// a stable one, and `~/.weave/silk/models.json` overrides every field.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct KnownModels {
    #[serde(default)]
    pub models: BTreeMap<String, CatalogModel>,
}

impl KnownModels {
    /// The table Silk ships.
    pub fn shipped() -> Self {
        let mut models = BTreeMap::new();
        let mut add = |id: &str, window: u64, aliases: &[&str]| {
            models.insert(
                id.to_string(),
                CatalogModel {
                    id: id.to_string(),
                    context_length: Some(window),
                    aliases: aliases.iter().map(|a| a.to_string()).collect(),
                    api: None,
                },
            );
        };
        add("claude-sonnet-4-20250514", 200_000, &["claude-sonnet-4"]);
        add("claude-3-5-haiku-20241022", 200_000, &["claude-3-5-haiku"]);
        add("gpt-4o", 128_000, &[]);
        add("gpt-4o-mini", 128_000, &[]);
        add("gemini-2.0-flash", 1_048_576, &[]);
        add("qwen3-8b", 32_768, &["qwen3-8b-instruct"]);
        add("llama-3.1-8b-instruct", 131_072, &[]);
        KnownModels { models }
    }

    /// The shipped table with `~/.weave/silk/models.json` laid over it. A
    /// missing or broken override file leaves the shipped table alone.
    pub fn load(override_path: Option<&Path>) -> Self {
        let mut known = KnownModels::shipped();
        let Some(path) = override_path else { return known };
        let Ok(text) = std::fs::read_to_string(path) else { return known };
        let Ok(overrides) = serde_json::from_str::<KnownModels>(&text) else { return known };
        for (id, model) in overrides.models {
            let entry = known
                .models
                .entry(id.clone())
                .or_insert_with(|| CatalogModel { id: id.clone(), ..Default::default() });
            if model.context_length.is_some() {
                entry.context_length = model.context_length;
            }
            if !model.aliases.is_empty() {
                entry.aliases = model.aliases;
            }
            if model.api.is_some() {
                entry.api = model.api;
            }
        }
        known
    }

    /// The override file's default location.
    pub fn default_override_path() -> Option<PathBuf> {
        let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME"))?;
        Some(PathBuf::from(home).join(".weave").join("silk").join("models.json"))
    }

    /// The model by id or alias, case-insensitively.
    pub fn find(&self, name: &str) -> Option<&CatalogModel> {
        let name = name.trim().to_ascii_lowercase();
        if let Some(found) = self.models.get(name.as_str()).or_else(|| {
            self.models.iter().find(|(id, _)| id.to_ascii_lowercase() == name).map(|(_, model)| model)
        }) {
            return Some(found);
        }
        self.models
            .values()
            .find(|model| model.aliases.iter().any(|alias| alias.to_ascii_lowercase() == name))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_known_providers_are_the_two_opencode_plans() {
        assert_eq!(catalog_for("OpenCode").map(|c| c.key), Some("opencode"));
        assert_eq!(catalog_for("opencode-go").map(|c| c.models_dev_id), Some("opencode-go"));
        assert!(catalog_for("nobody").is_none());
    }

    #[test]
    fn a_catalogue_round_trips_and_an_older_file_keeps_the_choices() {
        let dir = tempfile::tempdir().unwrap();
        let mut catalog = ModelCatalog::empty("opencode");
        catalog.models.insert(
            "m".into(),
            CatalogModel { id: "m".into(), context_length: Some(8192), ..Default::default() },
        );
        catalog.set_override("m", 4096);
        catalog.save(dir.path()).unwrap();

        let loaded = ModelCatalog::load(dir.path(), "opencode");
        assert_eq!(loaded, catalog);
        assert_eq!(loaded.context_for("m"), Some(4096));

        // An older format keeps the overrides only.
        let mut older = serde_json::to_value(&catalog).unwrap();
        older["version"] = json!(0);
        std::fs::write(ModelCatalog::path_for(dir.path(), "opencode"), older.to_string()).unwrap();
        let reloaded = ModelCatalog::load(dir.path(), "opencode");
        assert!(reloaded.models.is_empty());
        assert_eq!(reloaded.overrides.get("m"), Some(&4096));
    }

    #[test]
    fn a_missing_or_broken_file_is_an_empty_catalogue() {
        let dir = tempfile::tempdir().unwrap();
        assert!(ModelCatalog::load(dir.path(), "opencode").models.is_empty());
        std::fs::write(ModelCatalog::path_for(dir.path(), "opencode"), "{not json").unwrap();
        assert!(ModelCatalog::load(dir.path(), "opencode").models.is_empty());
    }

    #[test]
    fn the_endpoint_list_is_annotated_preserving_known_windows() {
        let mut catalog = ModelCatalog::empty("opencode");
        catalog.models.insert(
            "known".into(),
            CatalogModel { id: "known".into(), context_length: Some(100_000), ..Default::default() },
        );
        let mut models = BTreeMap::new();
        models.insert("known".to_string(), json!({"id": "known"}));
        models.insert("fresh".to_string(), json!({"id": "fresh", "context_length": 32000}));
        catalog.merge_endpoint(&models);
        assert_eq!(catalog.context_for("known"), Some(100_000));
        assert_eq!(catalog.context_for("fresh"), Some(32000));
        assert_eq!(catalog.ids(), vec!["fresh".to_string(), "known".to_string()]);
    }

    #[test]
    fn models_dev_annotates_windows_and_wire_formats() {
        let document = json!({
            "opencode": {"models": {
                "gpt-4o": {"limit": {"context": 128000}, "npm": "@ai-sdk/openai"},
                "claude-x": {"limit": {"context": 200000}, "npm": "@ai-sdk/anthropic"}
            }}
        });
        let mut catalog = ModelCatalog::empty("opencode");
        catalog.merge_models_dev(&document, "opencode");
        assert_eq!(catalog.context_for("gpt-4o"), Some(128_000));
        assert_eq!(catalog.models["claude-x"].api.as_deref(), Some("messages"));
        assert_eq!(catalog.models["gpt-4o"].api.as_deref(), Some("chat"));
        // A provider that is not in the document changes nothing.
        let before = catalog.clone();
        catalog.merge_models_dev(&document, "not-a-provider");
        assert_eq!(catalog, before);
    }

    #[test]
    fn an_override_wins_and_zero_removes_it() {
        let mut catalog = ModelCatalog::empty("opencode");
        catalog.set_override("m", 2048);
        assert_eq!(catalog.context_for("m"), Some(2048));
        catalog.set_override("m", 0);
        assert_eq!(catalog.context_for("m"), None);
    }

    #[test]
    fn an_unknown_window_stays_unknown() {
        let mut catalog = ModelCatalog::empty("opencode");
        catalog.merge_endpoint(&BTreeMap::from([("m".to_string(), json!({"id": "m"}))]));
        assert_eq!(catalog.context_for("m"), None);
        assert!(catalog.describe().contains("0 with a known window"));
    }

    #[test]
    fn the_shipped_table_knows_a_few_models_by_alias() {
        let known = KnownModels::shipped();
        assert_eq!(known.find("claude-sonnet-4").unwrap().context_length, Some(200_000));
        assert_eq!(known.find("GPT-4O").unwrap().context_length, Some(128_000));
        assert!(known.find("nobody's-model").is_none());
    }

    #[test]
    fn an_override_file_adds_and_replaces_models() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("models.json");
        std::fs::write(
            &path,
            json!({"models": {
                "my-model": {"id": "my-model", "context_length": 65536, "aliases": ["mine"]},
                "gpt-4o": {"id": "gpt-4o", "context_length": 64000}
            }})
            .to_string(),
        )
        .unwrap();
        let known = KnownModels::load(Some(&path));
        assert_eq!(known.find("my-model").unwrap().context_length, Some(65536));
        assert_eq!(known.find("mine").unwrap().context_length, Some(65536));
        assert_eq!(known.find("gpt-4o").unwrap().context_length, Some(64000));
        // The shipped entries the file did not mention survive.
        assert!(known.find("gemini-2.0-flash").is_some());
        // A missing file leaves the shipped table alone.
        assert_eq!(KnownModels::load(Some(&dir.path().join("nope.json"))), KnownModels::shipped());
    }
}
