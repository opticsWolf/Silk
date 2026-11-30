// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Credentials by name, never by value (D22, Python `credentials.py`).
//!
//! A saved graph carries the *name* of a credential — `OPENROUTER_API_KEY`
//! — and the value is looked up when a client is built, from the
//! environment or `~/.weave/silk/secrets.json`. That keeps a graph
//! shareable and keeps a key out of every status line, tooltip and log.
//!
//! A missing name is an ordinary state of the world, not a crash: the
//! message says exactly where to put the value, because that is the thing
//! the person has to do.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Where a named secret comes from.
pub trait SecretResolver: Send + Sync {
    /// The value, or `None` when nobody has set it.
    fn resolve(&self, name: &str) -> Option<String>;
}

/// The environment first, then `~/.weave/silk/secrets.json`.
///
/// The file wins nothing: the environment is the faster thing to change
/// for one run, and it is what a terminal user expects to work.
#[derive(Clone, Debug, Default)]
pub struct Secrets {
    file: Option<PathBuf>,
    /// Cached file contents: read once, because a run resolves the same
    /// handful of names on every request.
    loaded: Arc<std::sync::OnceLock<BTreeMap<String, String>>>,
}

impl Secrets {
    /// The process default: `~/.weave/silk/secrets.json`.
    pub fn from_home() -> Self {
        Secrets { file: home_secrets_path(), loaded: Arc::default() }
    }

    /// A specific file (tests, a per-project secret store).
    pub fn at(path: impl Into<PathBuf>) -> Self {
        Secrets { file: Some(path.into()), loaded: Arc::default() }
    }

    /// No file at all: the environment only.
    pub fn environment_only() -> Self {
        Secrets { file: None, loaded: Arc::default() }
    }

    pub fn file(&self) -> Option<&Path> {
        self.file.as_deref()
    }

    fn entries(&self) -> &BTreeMap<String, String> {
        self.loaded.get_or_init(|| {
            let Some(path) = self.file.as_deref() else { return BTreeMap::new() };
            let Ok(text) = std::fs::read_to_string(path) else { return BTreeMap::new() };
            let Ok(value) = serde_json::from_str::<serde_json::Value>(&text) else {
                return BTreeMap::new();
            };
            let mut out = BTreeMap::new();
            if let Some(object) = value.as_object() {
                for (key, value) in object {
                    if let Some(value) = value.as_str() {
                        out.insert(key.clone(), value.to_string());
                    }
                }
            }
            out
        })
    }
}

impl SecretResolver for Secrets {
    fn resolve(&self, name: &str) -> Option<String> {
        let name = name.trim();
        if name.is_empty() {
            return None;
        }
        if let Ok(value) = std::env::var(name) {
            if !value.trim().is_empty() {
                return Some(value);
            }
        }
        self.entries().get(name).cloned()
    }
}

/// `~/.weave/silk/secrets.json` on this machine.
pub fn home_secrets_path() -> Option<PathBuf> {
    let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")).map(PathBuf::from)?;
    Some(home.join(".weave").join("silk").join("secrets.json"))
}

/// The message a person acts on when a named secret has no value.
pub fn missing_credential(name: &str) -> String {
    if name.trim().is_empty() {
        "This endpoint needs a credential name, and none was set. Type the name of the \
environment variable that holds the key (for example OPENROUTER_API_KEY)."
            .to_string()
    } else {
        format!(
            "Credential '{name}' is not set. Set it in the environment, or add it to \
~/.weave/silk/secrets.json as {{\"{name}\": \"...\"}}. The graph carries the name, never the value."
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Named;
    impl SecretResolver for Named {
        fn resolve(&self, name: &str) -> Option<String> {
            (name == "SILK_TEST_KEY").then(|| "value".to_string())
        }
    }

    #[test]
    fn a_missing_name_says_where_to_put_it() {
        let message = missing_credential("OPENROUTER_API_KEY");
        assert!(message.contains("OPENROUTER_API_KEY"));
        assert!(message.contains("secrets.json"));
        assert!(missing_credential("").contains("credential name"));
    }

    #[test]
    fn the_environment_is_read() {
        // Not set anywhere: unknown names resolve to nothing rather than
        // to an empty string.
        assert_eq!(Secrets::environment_only().resolve("SILK_SURELY_UNSET_NAME"), None);
        assert_eq!(Secrets::environment_only().resolve(""), None);
    }

    #[test]
    fn the_file_is_read_once_and_unreadable_files_are_empty() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("secrets.json");
        std::fs::write(&path, r#"{"SILK_FILE_KEY": "from-file"}"#).unwrap();
        let secrets = Secrets::at(&path);
        assert_eq!(secrets.resolve("SILK_FILE_KEY").as_deref(), Some("from-file"));
        // Rewriting the file does not change the answer: it was read once.
        std::fs::write(&path, "{}").unwrap();
        assert_eq!(secrets.resolve("SILK_FILE_KEY").as_deref(), Some("from-file"));
        let missing = Secrets::at(dir.path().join("nope.json"));
        assert_eq!(missing.resolve("SILK_FILE_KEY"), None);
    }

    #[test]
    fn a_trait_object_resolves_by_name() {
        let resolver: Arc<dyn SecretResolver> = Arc::new(Named);
        assert_eq!(resolver.resolve("SILK_TEST_KEY").as_deref(), Some("value"));
        assert_eq!(resolver.resolve("OTHER"), None);
    }
}
