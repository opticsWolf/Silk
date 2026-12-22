// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Where a plugin binary is (`embroider` or `bobine-plugin`) and whether it is
//! the build this Silk pins (`--version`), plus the discovery records that let
//! Silk join a plugin another process already started.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use serde::Deserialize;
use silk_sandbox::process::{self, SpawnPolicy};
use tokio::sync::Mutex;

use super::{OnnxConfig, OnnxError, PluginKind, EXPECTED_BOBINE_VERSION, EXPECTED_EMBROIDER_VERSION};

/// The search for a plugin binary and its `--version` pin, with the one
/// executable both settle on cached for the life of the manager.
pub(crate) struct BinaryDiscovery {
    plugin: PluginKind,
    /// An exact binary from the config (a test's), beating every other step.
    configured: Option<PathBuf>,
    /// Overrides `~/.weave/plugins` (a test's installed plugin root).
    plugin_root: Option<PathBuf>,
    /// The `--version` probe's bound.
    probe_timeout: Duration,
    /// The probed executable: discovery and `--version` happen once.
    cached: Mutex<Option<PathBuf>>,
}

impl BinaryDiscovery {
    pub(super) fn new(config: &OnnxConfig) -> BinaryDiscovery {
        BinaryDiscovery {
            plugin: config.plugin,
            configured: config.exe.clone(),
            plugin_root: config.plugin_root.clone(),
            probe_timeout: config.probe_timeout,
            cached: Mutex::new(None),
        }
    }

    /// The pinned executable: discovered once, and probed once.
    pub(super) async fn executable(&self) -> Result<PathBuf, OnnxError> {
        let mut cached = self.cached.lock().await;
        if let Some(exe) = cached.as_ref() {
            return Ok(exe.clone());
        }
        let exe = self.discover()?;
        self.probe(&exe).await?;
        *cached = Some(exe.clone());
        Ok(exe)
    }

    /// Where the plugin's binary is, in the order the task agreed on:
    ///
    /// 1. the configured binary (a test's), else the plugin's environment
    ///    variable (`SILK_EMBROIDER` or `SILK_BOBINE`); a variable that points
    ///    at nothing is an error, never a silent fall-through;
    /// 2. the installed Weave plugin directory
    ///    (`~/.weave/plugins/opticswolf/<id>/bin/<binary>`);
    /// 3. `PATH`.
    ///
    /// Each step is its own answer: the ones that name a binary say so and stop
    /// the search, and every path this walked past goes into the refusal.
    pub(super) fn discover(&self) -> Result<PathBuf, OnnxError> {
        let plugin = self.plugin;
        let name = binary_name(plugin);
        if let Some(exe) = &self.configured {
            return configured(plugin, exe);
        }
        if let Some(found) = from_env(plugin) {
            return found;
        }
        let mut tried: Vec<PathBuf> = Vec::new();
        if let Some(found) = installed(plugin, self.plugin_root.as_deref(), &name, &mut tried) {
            return Ok(found);
        }
        if let Some(found) = on_path(&name) {
            return Ok(found);
        }
        tried.push(PathBuf::from("<every directory on PATH>"));
        Err(OnnxError::NotFound {
            detail: missing(plugin),
            tried: tried.iter().map(|p| p.display().to_string()).collect(),
        })
    }

    /// `<bin> --version` must name the embroider this Silk pins: a host built
    /// against another one serves other vectors (and bobine writes other
    /// documents).
    pub(super) async fn probe(&self, exe: &Path) -> Result<(), OnnxError> {
        let plugin = self.plugin;
        let label = plugin.binary();
        let build = || {
            let mut command = tokio::process::Command::new(exe);
            command.arg("--version");
            command.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
            command.kill_on_drop(true);
            process::no_console(&mut command);
            command
        };
        let child =
            process::spawn(SpawnPolicy::LogAndContinue, build, label).map_err(|err| OnnxError::Start {
                exe: exe.display().to_string(),
                detail: format!("cannot run it (--version): {err}"),
            })?;
        let probed =
            tokio::time::timeout(self.probe_timeout, child.wait_with_output(process::OUTPUT_CAP)).await;
        let output = match probed {
            Ok(Ok(output)) => output,
            Ok(Err(err)) => {
                return Err(OnnxError::Start {
                    exe: exe.display().to_string(),
                    detail: format!("cannot read its --version answer: {err}"),
                })
            }
            Err(_) => {
                return Err(OnnxError::Start {
                    exe: exe.display().to_string(),
                    detail: format!("--version did not answer within {} ms", self.probe_timeout.as_millis()),
                })
            }
        };
        let text = format!(
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        // A `--version` that failed did not answer: a binary that prints the
        // right build and then exits non-zero is not a binary to run.
        if !output.status.success() {
            return Err(OnnxError::Start {
                exe: exe.display().to_string(),
                detail: format!("`--version` failed ({}): {}", output.status, first_line(&text)),
            });
        }
        check_version(plugin, exe, &text)
    }
}

fn check_version(plugin: PluginKind, exe: &Path, text: &str) -> Result<(), OnnxError> {
    match embroider_version(text) {
        Some(found) if found == EXPECTED_EMBROIDER_VERSION => {}
        found => {
            return Err(OnnxError::VersionMismatch {
                plugin: plugin.id().to_string(),
                exe: exe.display().to_string(),
                expected: EXPECTED_EMBROIDER_VERSION.to_string(),
                found: found.map_or_else(|| first_line(text), str::to_string),
            });
        }
    }
    if plugin == PluginKind::Bobine {
        match bobine_version(text) {
            Some(found) if found == EXPECTED_BOBINE_VERSION => {}
            found => {
                return Err(OnnxError::VersionMismatch {
                    plugin: plugin.id().to_string(),
                    exe: exe.display().to_string(),
                    expected: EXPECTED_BOBINE_VERSION.to_string(),
                    found: found.map_or_else(|| first_line(text), str::to_string),
                });
            }
        }
    }
    Ok(())
}

/// Extract a tagged version token (`<marker><version>`) without stripping
/// pre-release or build suffixes.
fn tagged_version<'a>(text: &'a str, markers: &[&str]) -> Option<&'a str> {
    for marker in markers {
        if let Some(start) = text.find(marker) {
            let rest = &text[start + marker.len()..];
            // Keep pre-release and build suffixes (`0.17.1-rc.1`, `0.17.1+git`)
            // in the token: only whitespace, `)` and `,` end it, so a suffix
            // cannot be silently dropped to match the bare version.
            let end = rest.find(|c: char| c.is_whitespace() || c == ')' || c == ',').unwrap_or(rest.len());
            let version = &rest[..end];
            if !version.is_empty() {
                return Some(version);
            }
        }
    }
    None
}

/// The `(embroider <version>)` token of a `--version` answer.
///
/// The token is compared whole: `contains("embroider 0.17.1")` would accept
/// `0.17.10` as well, and that is a different engine. Both plugin prefixes are
/// accepted: `embroider-plugin <crate> (embroider 0.17.1)` and
/// `bobine-plugin <crate> (bobine 0.13.0, embroider 0.17.1)`.
pub(super) fn embroider_version(text: &str) -> Option<&str> {
    tagged_version(text, &["(embroider ", "embroider "])
}

/// The `bobine <version>` token of a `bobine-plugin --version` answer.
pub(super) fn bobine_version(text: &str) -> Option<&str> {
    tagged_version(text, &["(bobine ", "bobine "])
}

/// The first non-empty line, for an error message about a binary that said
/// nothing useful.
pub(super) fn first_line(text: &str) -> String {
    text.lines().map(str::trim).find(|line| !line.is_empty()).unwrap_or("<no output>").to_string()
}

/// The executable's own name, with this platform's suffix.
pub(crate) fn binary_name(plugin: PluginKind) -> String {
    if cfg!(windows) {
        format!("{}.exe", plugin.binary())
    } else {
        plugin.binary().to_string()
    }
}

/// Step 1a: the binary the config names. A configured path that is not there is
/// an error of its own, not a step skipped: a test's binary is a request.
fn configured(plugin: PluginKind, exe: &Path) -> Result<PathBuf, OnnxError> {
    if exe.is_file() {
        return Ok(exe.to_path_buf());
    }
    Err(OnnxError::NotFound {
        detail: format!("the configured {} '{}' does not exist", plugin.plugin_id(), exe.display()),
        tried: vec![exe.display().to_string()],
    })
}

/// Step 1b: `SILK_EMBROIDER` or `SILK_BOBINE`. Some answer — including a
/// refusal, because a variable that points at nothing is an error and never a
/// silent fall-through — or `None` when it is unset or empty.
fn from_env(plugin: PluginKind) -> Option<Result<PathBuf, OnnxError>> {
    let key = plugin.env_var();
    let raw = PathBuf::from(std::env::var_os(key)?);
    if raw.as_os_str().is_empty() {
        return None;
    }
    Some(if raw.is_file() {
        Ok(raw)
    } else {
        Err(OnnxError::NotFound {
            detail: format!(
                "{key} points at '{}' for the {} plugin, which is not a file",
                raw.display(),
                plugin.plugin_id()
            ),
            tried: vec![raw.display().to_string()],
        })
    })
}

/// Step 2: the installed Weave plugin directory
/// `<plugin root>/opticswolf/<id>/bin/<binary>` (the archive layout Weave's
/// provisioning unpacks). A direct `<dir>/<binary>` is also accepted for a
/// hand-copied install.
fn installed(
    plugin: PluginKind,
    root_override: Option<&Path>,
    name: &str,
    tried: &mut Vec<PathBuf>,
) -> Option<PathBuf> {
    let root = match root_override {
        Some(root) => root.to_path_buf(),
        None => home_dir()?.join(".weave").join("plugins"),
    };
    let dir = root.join("opticswolf").join(plugin.id());
    for candidate in [dir.join("bin").join(name), dir.join(name)] {
        if candidate.is_file() {
            return Some(candidate);
        }
        tried.push(candidate);
    }
    None
}

/// Step 3: `PATH`.
fn on_path(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path).map(|dir| dir.join(name)).find(|candidate| candidate.is_file())
}

/// The one sentence a host that is nowhere gets: what to install, and where to
/// point Silk at it.
fn missing(plugin: PluginKind) -> String {
    format!(
        "Silk cannot find the {} plugin binary '{}' (package {}). Install the Weave plugin under \
         ~/.weave/plugins/opticswolf/{}/bin/ (or wherever the plugin archive was unpacked), put it \
         on PATH, or set {}",
        plugin.plugin_id(),
        binary_name(plugin),
        plugin.package(),
        plugin.id(),
        plugin.env_var()
    )
}

/// One discovery record written by a plugin after it bound its listener.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub(crate) struct ServiceRecord {
    /// Base URL of the loopback HTTP endpoint (no trailing slash once read).
    pub url: String,
    /// Process id that owns the endpoint.
    pub pid: u32,
    /// The plugin binary's version, when the record names one.
    #[serde(default)]
    pub version: String,
    /// The linked embroider version, when the record names one.
    #[serde(default)]
    pub engine_version: Option<String>,
    /// The ONNX Runtime version, when the engine exposes one.
    #[serde(default)]
    pub ort_version: Option<String>,
    /// Unix seconds when the endpoint came up.
    #[serde(default)]
    pub started_at: Option<u64>,
}

/// The discovery records for `plugin` whose recorded pid is still alive, in
/// lookup order. A dead pid's record is removed as stale; the caller still
/// checks `/health` before trusting a live one.
pub(crate) fn live_records(config: &OnnxConfig, plugin: PluginKind) -> Vec<ServiceRecord> {
    let mut records = Vec::new();
    for path in record_paths(config, plugin) {
        let Ok(bytes) = std::fs::read(&path) else { continue };
        let Ok(mut record) = serde_json::from_slice::<ServiceRecord>(&bytes) else { continue };
        if record.pid == 0 || record.url.trim().is_empty() {
            let _ = std::fs::remove_file(&path);
            continue;
        }
        if !silk_okf::pid_alive(record.pid) {
            let _ = std::fs::remove_file(&path);
            continue;
        }
        record.url = record.url.trim_end_matches('/').to_string();
        records.push(record);
    }
    records
}

/// Every place a plugin's record may live, in order. The two plugins currently
/// disagree on the state root (plugin-common uses `dirs::state_dir()` with
/// `WEAVE_PLUGINS_STATE_DIR`; bobine uses `WEAVE_STATE_DIR` or `~/.weave`), so
/// both families are checked. A configured `discovery_dir` isolates a test's
/// plugins from the user's running ones.
fn record_paths(config: &OnnxConfig, plugin: PluginKind) -> Vec<PathBuf> {
    silk_okf::paths::plugin_record_paths(plugin.id(), config.discovery_dir.as_deref())
}

fn home_dir() -> Option<PathBuf> {
    silk_okf::paths::home_dir()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn binary_name_on_this_platform(plugin: PluginKind) -> String {
        if cfg!(windows) {
            format!("{}.exe", plugin.binary())
        } else {
            plugin.binary().to_string()
        }
    }

    #[test]
    fn the_installed_weave_layout_names_the_plugin_binary() {
        let root = tempfile::tempdir().unwrap();
        let plugin = PluginKind::Embroider;
        let path = root
            .path()
            .join("opticswolf")
            .join(plugin.id())
            .join("bin")
            .join(binary_name_on_this_platform(plugin));
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, b"not a program").unwrap();
        let mut tried = Vec::new();
        assert_eq!(
            installed(plugin, Some(root.path()), &binary_name_on_this_platform(plugin), &mut tried),
            Some(path)
        );
    }

    #[test]
    fn bobine_and_embroider_have_their_own_binary_discovery_names() {
        assert_eq!(PluginKind::Embroider.id(), "embroider");
        assert_eq!(PluginKind::Embroider.binary(), "embroider");
        assert_eq!(PluginKind::Embroider.package(), "embroider-plugin");
        assert_eq!(PluginKind::Embroider.env_var(), "SILK_EMBROIDER");
        assert_eq!(PluginKind::Bobine.id(), "bobine");
        assert_eq!(PluginKind::Bobine.binary(), "bobine-plugin");
        assert_eq!(PluginKind::Bobine.package(), "bobine-plugin");
        assert_eq!(PluginKind::Bobine.env_var(), "SILK_BOBINE");
    }

    #[test]
    fn the_plugin_version_line_carries_the_engine_under_either_prefix() {
        assert_eq!(embroider_version("embroider-plugin 0.1.0 (embroider 0.17.1)"), Some("0.17.1"));
        assert_eq!(
            embroider_version("bobine-plugin 0.1.0 (bobine 0.13.0, embroider 0.17.1)"),
            Some("0.17.1")
        );
        assert_eq!(embroider_version("embroider-plugin 0.1.0"), None);
        assert_eq!(
            embroider_version("embroider-plugin 0.1.0 (embroider 0.17.1-rc.1)"),
            Some("0.17.1-rc.1"),
            "a pre-release suffix is part of the version token"
        );
        assert_ne!(embroider_version("embroider-plugin 0.1.0 (embroider 0.17.1-rc.1)"), Some("0.17.1"));
        assert_eq!(
            embroider_version("bobine-plugin 0.1.0 (bobine 0.13.0, embroider 0.17.1+build.2)"),
            Some("0.17.1+build.2"),
            "a build suffix runs to the closing parenthesis"
        );
        assert_eq!(bobine_version("bobine-plugin 0.1.0 (bobine 0.13.0, embroider 0.17.1)"), Some("0.13.0"));
        assert_eq!(
            bobine_version("bobine-plugin 0.1.0 (bobine 0.13.0-rc.1, embroider 0.17.1)"),
            Some("0.13.0-rc.1")
        );
        assert_eq!(bobine_version("embroider-plugin 0.1.0 (embroider 0.17.1)"), None);
    }

    #[test]
    fn bobine_probe_checks_both_embroider_and_bobine_versions() {
        let exe = Path::new("bobine-plugin");
        let ok = format!(
            "bobine-plugin 0.1.0 (bobine {EXPECTED_BOBINE_VERSION}, embroider {EXPECTED_EMBROIDER_VERSION})"
        );
        assert!(check_version(PluginKind::Bobine, exe, &ok).is_ok());

        let wrong_bobine =
            format!("bobine-plugin 0.1.0 (bobine 0.12.0, embroider {EXPECTED_EMBROIDER_VERSION})");
        let err = check_version(PluginKind::Bobine, exe, &wrong_bobine).unwrap_err();
        assert!(matches!(err, OnnxError::VersionMismatch { expected, found, .. }
                if expected == EXPECTED_BOBINE_VERSION && found == "0.12.0"));

        let missing_bobine = format!("bobine-plugin 0.1.0 (embroider {EXPECTED_EMBROIDER_VERSION})");
        let err = check_version(PluginKind::Bobine, exe, &missing_bobine).unwrap_err();
        assert!(
            matches!(err, OnnxError::VersionMismatch { expected, .. } if expected == EXPECTED_BOBINE_VERSION)
        );

        let wrong_embroider =
            format!("bobine-plugin 0.1.0 (bobine {EXPECTED_BOBINE_VERSION}, embroider 0.16.0)");
        let err = check_version(PluginKind::Bobine, exe, &wrong_embroider).unwrap_err();
        assert!(matches!(err, OnnxError::VersionMismatch { expected, found, .. }
                if expected == EXPECTED_EMBROIDER_VERSION && found == "0.16.0"));

        // Embroider only checks embroider_version.
        assert!(check_version(PluginKind::Embroider, Path::new("embroider"), &missing_bobine).is_ok());
    }
}
