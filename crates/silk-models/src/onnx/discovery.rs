// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Where `silk-onnx-serve` is (§11.2's search order) and whether it is the
//! embroider build this Silk pins (`--version`).

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use silk_sandbox::process::{self, SpawnPolicy};
use tokio::sync::Mutex;

use super::{OnnxConfig, OnnxError, BINARY_NAME, EXPECTED_EMBROIDER_VERSION};

/// The search for `silk-onnx-serve` and its `--version` pin, with the one
/// executable both settle on cached for the life of the manager.
pub(crate) struct BinaryDiscovery {
    /// An exact binary from the config (a test's), beating every other step.
    configured: Option<PathBuf>,
    /// Silk's state root: `<root>/bin` is step 3 of the search.
    root: PathBuf,
    /// The `--version` probe's bound.
    probe_timeout: Duration,
    /// The probed executable: discovery and `--version` happen once.
    cached: Mutex<Option<PathBuf>>,
}

impl BinaryDiscovery {
    pub(super) fn new(config: &OnnxConfig) -> BinaryDiscovery {
        BinaryDiscovery {
            configured: config.exe.clone(),
            root: config.root.clone(),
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

    /// Where `silk-onnx-serve[.exe]` is, in §11.2's order.
    ///
    /// 1. the configured binary (a test's), else `SILK_ONNX_SERVE` — a
    ///    variable that points at nothing is an error, never a silent
    ///    fall-through;
    /// 2. beside this executable: `<exe_dir>/`, `<exe_dir>/sidecars/`, and
    ///    for `cargo test` (`<exe_dir>` is `deps`) `<exe_dir>/../`;
    /// 3. `<root>/bin/` (`~/.weave/silk/bin/`);
    /// 4. `PATH`.
    ///
    /// Each step is its own answer: the ones that name a binary say so and stop
    /// the search, and every path this walked past goes into the refusal.
    pub(super) fn discover(&self) -> Result<PathBuf, OnnxError> {
        let name = binary_name();
        let name = name.as_str();
        if let Some(exe) = &self.configured {
            return configured(exe);
        }
        if let Some(found) = from_env() {
            return found;
        }
        let mut tried: Vec<PathBuf> = Vec::new();
        if let Some(found) = beside_current(name, &mut tried) {
            return Ok(found);
        }
        let installed = self.root.join("bin").join(name);
        if installed.is_file() {
            return Ok(installed);
        }
        tried.push(installed);
        if let Some(found) = on_path(name) {
            return Ok(found);
        }
        tried.push(PathBuf::from("<every directory on PATH>"));
        Err(OnnxError::NotFound {
            detail: missing(name),
            tried: tried.iter().map(|path| path.display().to_string()).collect(),
        })
    }

    /// `<bin> --version` must name the embroider this Silk pins: a host built
    /// against another one serves other vectors.
    pub(super) async fn probe(&self, exe: &Path) -> Result<(), OnnxError> {
        let build = || {
            let mut command = tokio::process::Command::new(exe);
            command.arg("--version");
            command.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
            command.kill_on_drop(true);
            process::no_console(&mut command);
            command
        };
        let child = process::spawn(SpawnPolicy::LogAndContinue, build, "silk-onnx-serve").map_err(|err| {
            OnnxError::Start {
                exe: exe.display().to_string(),
                detail: format!("cannot run it (--version): {err}"),
            }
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
        match embroider_version(&text) {
            Some(found) if found == EXPECTED_EMBROIDER_VERSION => Ok(()),
            found => Err(OnnxError::VersionMismatch {
                exe: exe.display().to_string(),
                expected: EXPECTED_EMBROIDER_VERSION.to_string(),
                found: found.map_or_else(|| first_line(&text), str::to_string),
            }),
        }
    }
}

/// The `embroider <version>` token of a `--version` answer.
///
/// The token is compared whole: `contains("embroider 0.16.1")` would accept
/// `0.16.10` as well, and that is a different engine.
pub(super) fn embroider_version(text: &str) -> Option<&str> {
    let marker = "embroider ";
    let start = text.find(marker)? + marker.len();
    let rest = &text[start..];
    let end = rest.find(|c: char| !(c.is_ascii_digit() || c == '.')).unwrap_or(rest.len());
    let version = &rest[..end];
    (!version.is_empty()).then_some(version)
}

/// The first non-empty line, for an error message about a binary that said
/// nothing useful.
pub(super) fn first_line(text: &str) -> String {
    text.lines().map(str::trim).find(|line| !line.is_empty()).unwrap_or("<no output>").to_string()
}

/// The executable's own name, with this platform's suffix.
fn binary_name() -> String {
    if cfg!(windows) {
        format!("{BINARY_NAME}.exe")
    } else {
        BINARY_NAME.to_string()
    }
}

/// Step 1a: the binary the config names. A configured path that is not there is
/// an error of its own, not a step skipped: a test's binary is a request.
fn configured(exe: &Path) -> Result<PathBuf, OnnxError> {
    if exe.is_file() {
        return Ok(exe.to_path_buf());
    }
    Err(OnnxError::NotFound {
        detail: format!("the configured silk-onnx-serve '{}' does not exist", exe.display()),
        tried: vec![exe.display().to_string()],
    })
}

/// Step 1b: `SILK_ONNX_SERVE`. Some answer — including a refusal, because a
/// variable that points at nothing is an error and never a silent
/// fall-through — or `None` when it is unset or empty.
fn from_env() -> Option<Result<PathBuf, OnnxError>> {
    let raw = PathBuf::from(std::env::var_os("SILK_ONNX_SERVE")?);
    if raw.as_os_str().is_empty() {
        return None;
    }
    Some(if raw.is_file() {
        Ok(raw)
    } else {
        Err(OnnxError::NotFound {
            detail: format!("SILK_ONNX_SERVE points at '{}', which is not a file", raw.display()),
            tried: vec![raw.display().to_string()],
        })
    })
}

/// Step 2: beside this executable — `<exe_dir>/`, `<exe_dir>/sidecars/`, and,
/// for `cargo test` (`<exe_dir>` is `deps`), `<exe_dir>/../`.
///
/// Every candidate that was looked at and was not there goes into *tried*, so
/// the refusal can name the places it walked past.
fn beside_current(name: &str, tried: &mut Vec<PathBuf>) -> Option<PathBuf> {
    let current = std::env::current_exe().ok()?;
    let dir = current.parent()?;
    let mut siblings = vec![dir.join(name), dir.join("sidecars").join(name)];
    if dir.file_name().is_some_and(|last| last == "deps") {
        if let Some(build) = dir.parent() {
            siblings.push(build.join(name));
        }
    }
    for candidate in siblings {
        if candidate.is_file() {
            return Some(candidate);
        }
        tried.push(candidate);
    }
    None
}

/// Step 4: `PATH`.
fn on_path(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path).map(|dir| dir.join(name)).find(|candidate| candidate.is_file())
}

/// The one sentence a host that is nowhere gets: what to build, and where to
/// point Silk at it.
fn missing(name: &str) -> String {
    format!(
        "Silk cannot find {name}. Build it (cargo build -p silk-onnx-serve), copy it \
         beside silk, or set SILK_ONNX_SERVE"
    )
}
