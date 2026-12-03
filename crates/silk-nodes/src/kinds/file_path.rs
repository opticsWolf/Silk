// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The file paths a kind is pointed at, spelled one way for every kind here.
//!
//! Five of this group's kinds take a path from a widget or a wire — a model
//! file, a document, a workbook, a JATS article — and every one of them has to
//! answer the same three questions before it can do anything: is there one, is
//! it this platform's spelling of home, and what is it absolutely? Python's
//! `Path(...).expanduser().resolve()` is the rule all of them used, so it lives
//! here once rather than once per kind.
//!
//! `stem` is Silk's, not the platform's: [`LlamaSpec`] names a pool
//! `gguf:<stem>` from a path split on **both** separators, so a saved Windows
//! config reads the same on Unix. `std::path::Path::file_stem` would not do
//! that, and a pool id that changes with the platform is a pool that starts
//! twice.
//!
//! [`LlamaSpec`]: https://docs.rs/silk-models

use std::path::{Path, PathBuf};

/// *raw*, with a leading `~` replaced by the user's home directory.
///
/// Python's `Path.expanduser`, and no more than that: `~` alone, or `~/` (and
/// the Windows `~\`), and nothing else — `~someone` is left as it is, because
/// guessing which account was meant is how a node reads the wrong file.
pub fn expand_home(raw: &str) -> PathBuf {
    let Some(rest) = raw.strip_prefix('~') else {
        return PathBuf::from(raw);
    };
    // `~`, `~/…` and `~\…`; `~someone` is an account name, not a home.
    let Some(tail) = rest.strip_prefix(['/', '\\']).or(rest.is_empty().then_some("")) else {
        return PathBuf::from(raw);
    };
    let Some(home) = home() else {
        return PathBuf::from(raw);
    };
    if tail.is_empty() {
        home
    } else {
        home.join(tail)
    }
}

/// The user's home directory, as `directories`-free code finds it.
fn home() -> Option<PathBuf> {
    let key = if cfg!(windows) { "USERPROFILE" } else { "HOME" };
    let value = std::env::var_os(key).filter(|value| !value.is_empty())?;
    Some(PathBuf::from(value))
}

/// *path*, made absolute and tidied, without requiring it to exist.
///
/// Python's `Path.resolve()` (which is non-strict by default): a relative path
/// is joined to the working directory and `.`/`..` are folded, but a path that
/// does not exist yet still resolves. A path that cannot be made absolute (no
/// working directory) is returned unchanged rather than refused: the caller's
/// own existence check gives the better message.
pub fn absolute(path: &Path) -> PathBuf {
    std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf())
}

/// The file name, or `""` for a path that has none (`/`).
pub fn file_name(path: &Path) -> String {
    path.file_name().map(|name| name.to_string_lossy().into_owned()).unwrap_or_default()
}

/// The name without its extension, split on both separators (see the module
/// note), and `"model"` for a path with no name at all.
pub fn stem(path: &Path) -> String {
    let text = path.to_string_lossy();
    let name = text.rsplit(['/', '\\']).next().unwrap_or("");
    let stem = match name.rsplit_once('.') {
        Some((stem, _)) if !stem.is_empty() => stem,
        _ => name,
    };
    if stem.is_empty() {
        "model".to_string()
    } else {
        stem.to_string()
    }
}

/// Whether *path*'s extension is one of *suffixes*, ignoring case.
///
/// Python compared `path.suffix.lower()` against lower-case suffixes, which is
/// what a `.PDF` saved by a camera needs.
pub fn has_suffix(path: &Path, suffixes: &[&str]) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| suffixes.iter().any(|suffix| ext.eq_ignore_ascii_case(suffix)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_leading_tilde_is_home_and_a_name_is_not() {
        let home = home().expect("a test process has a home directory");
        assert_eq!(expand_home("~"), home);
        assert_eq!(expand_home("~/models/x.gguf"), home.join("models").join("x.gguf"));
        assert_eq!(expand_home("~someone/x"), PathBuf::from("~someone/x"));
        assert_eq!(expand_home("/tmp/x"), PathBuf::from("/tmp/x"));
        assert_eq!(expand_home(""), PathBuf::from(""));
    }

    #[test]
    fn a_relative_path_becomes_absolute_and_an_absolute_one_is_kept() {
        let relative = absolute(Path::new("models/x.gguf"));
        assert!(relative.is_absolute(), "{relative:?}");
        assert!(relative.ends_with("models/x.gguf"));
        let saved = std::path::absolute(Path::new("/nowhere/x.gguf")).unwrap();
        assert_eq!(absolute(Path::new("/nowhere/x.gguf")), saved);
    }

    #[test]
    fn the_stem_splits_both_separators_and_keeps_the_name() {
        assert_eq!(stem(Path::new("/models/qwen3-8b.gguf")), "qwen3-8b");
        // Silk's rule, not the platform's: a Windows path read on Unix keeps
        // its stem, so the pool id is the same on every platform.
        assert_eq!(stem(Path::new(r"C:\models\bge-m3.gguf")), "bge-m3");
        assert_eq!(stem(Path::new("/models/.hidden")), ".hidden");
        assert_eq!(stem(Path::new("")), "model");
        assert_eq!(file_name(Path::new("/models/x.gguf")), "x.gguf");
        assert_eq!(file_name(Path::new("/")), "");
    }

    #[test]
    fn a_suffix_is_compared_without_case() {
        assert!(has_suffix(Path::new("a.PDF"), &["pdf"]));
        assert!(has_suffix(Path::new("a.nxml"), &["xml", "nxml"]));
        assert!(!has_suffix(Path::new("a.docx"), &["xml", "nxml"]));
        assert!(!has_suffix(Path::new("a"), &["pdf"]));
    }
}
