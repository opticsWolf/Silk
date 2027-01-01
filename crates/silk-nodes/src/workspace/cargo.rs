// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The optional `<container>/.cargo/config.toml` that makes debug builds
//! smaller for every worktree under the container.
//!
//! Cargo reads `.cargo/config.toml` from every parent folder, so this one file
//! reaches the agents that run cargo themselves, Claude Code and OpenCode
//! included, without changing any project file. Silk only ever overwrites or
//! deletes a file that carries its own marker.

use std::path::Path;

/// The marker that says Silk wrote the file.
pub const MARKER: &str = "Silk wrote this file";

/// The file's whole contents.
pub fn config_text() -> String {
    format!(
        "# {MARKER} for the Workspace node's Smaller builds setting.\n\
         # Cargo reads this folder for every worktree under it.\n\
         # Delete this file to stop using it.\n\
         \n\
         [profile.dev]\n\
         debug = \"line-tables-only\"\n"
    )
}

/// Whether *text* carries Silk's marker.
pub fn has_marker(text: &str) -> bool {
    text.lines().any(|line| line.contains(MARKER))
}

fn path_of(container: &Path) -> std::path::PathBuf {
    container.join(".cargo").join("config.toml")
}

/// Write, keep or remove the cargo settings file for *container*, answering a
/// note for the status line when a file Silk did not write is in the way.
pub fn apply(container: &Path, enabled: bool) -> Result<Option<String>, String> {
    let path = path_of(container);
    let existing = match std::fs::read_to_string(&path) {
        Ok(text) => Some(text),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
        Err(error) => return Err(format!("{}: {error}", path.display())),
    };
    if enabled {
        if let Some(text) = existing {
            if !has_marker(&text) {
                return Ok(Some(format!("Left {} alone because Silk did not write it.", path.display())));
            }
            if text != config_text() {
                std::fs::write(&path, config_text())
                    .map_err(|error| format!("{}: {error}", path.display()))?;
            }
        } else {
            let folder = container.join(".cargo");
            std::fs::create_dir_all(&folder).map_err(|error| format!("{}: {error}", folder.display()))?;
            std::fs::write(&path, config_text()).map_err(|error| format!("{}: {error}", path.display()))?;
        }
        return Ok(None);
    }
    match existing {
        Some(text) if has_marker(&text) => {
            std::fs::remove_file(&path).map_err(|error| format!("{}: {error}", path.display()))?;
            Ok(None)
        }
        Some(_) => Ok(Some(format!("Left {} in place because Silk did not write it.", path.display()))),
        None => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_marker_is_in_the_config_it_writes() {
        let text = config_text();
        assert!(has_marker(&text));
        assert!(text.contains("[profile.dev]"));
        assert!(text.contains("debug = \"line-tables-only\""));
        assert!(!text.contains("target-dir"));
        assert!(!text.contains("build-dir"));
    }
}
