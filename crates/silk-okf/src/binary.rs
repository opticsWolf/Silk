// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Which `canette` or `okf` to run for the session database, and whether it is
//! the release Silk links (§12.2, OKF-10, M1b).
//!
//! Knowledge graphs are served by the `opticswolf/brocart` plugin
//! ([`crate::brocart`]), not from this lookup. For the workspace session
//! database (`<workspace>/.silk/session.okf`) Silk prefers the lean
//! session-only server **`canette`** (M1b), looked up next to `okf`:
//!
//! 1. an explicit configured path (`DaemonOptions::canette`), then
//!    `SILK_CANETTE`;
//! 2. `~/.weave/silk/bin/canette/canette[.exe]` (`weave-dev sidecar install
//!    canette`), then `~/.weave/silk/bin/canette[.exe]`;
//! 3. `PATH`.
//!
//! When no `canette` is found it falls back to `okf serve --mode session`
//! using the `okf` lookup below. Neither is retried: a server that cannot
//! start is the D4 refusal.
//!
//! The `okf` fallback binary is not a library Silk builds. Three places are
//! looked in, in this order:
//!
//! 1. `SILK_OKF`, a path a person chose (a test, a checkout built by hand);
//! 2. `~/.weave/silk/bin/okf/okf[.exe]`, where Weave's installer
//!    (`weave-dev sidecar install okf`) puts it with its libraries, then a
//!    binary dropped straight into `~/.weave/silk/bin/okf[.exe]`;
//! 3. `PATH`.
//!
//! Then the release is checked: **major.minor must equal the okfgraph this
//! build links**, because the ops Silk sends are the types in
//! `okfgraph::meta::contract` and a 0.17 binary does not know 0.18's token, its
//! leases or its `JOB_IN_PROGRESS`. The version is asked for twice: OKF-10's
//! `okf --version --json` when it answers, else the plain `okf 0.18.0` line an
//! older release prints.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::error::{Error, Result};

/// The environment variable that names the `okf` Silk must use.
pub const ENV: &str = "SILK_OKF";

/// The environment variable that names the `canette` session server Silk
/// prefers for the session database.
pub const CANETTE_ENV: &str = "SILK_CANETTE";

/// The okfgraph release this crate links, and therefore the release `okf` must
/// be (`okfgraph::VERSION`).
pub const LINKED: &str = okfgraph::VERSION;

/// How long the binary gets to answer `--version`.
pub const PROBE_TIMEOUT: Duration = Duration::from_secs(15);

/// A `major.minor.patch` release.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct OkfVersion {
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
}

impl OkfVersion {
    /// The release `text` names, wherever in it the number sits
    /// (`okf 0.18.0`, `0.18.0`, `okf version 0.18.0`).
    pub fn parse(text: &str) -> Option<OkfVersion> {
        text.split(|c: char| c.is_whitespace() || c == ',' || c == '(' || c == ')').find_map(parse_token)
    }

    /// Whether two releases speak one op contract: same major and minor, which
    /// is what §12.2 asks of a binary.
    pub fn compatible(&self, other: OkfVersion) -> bool {
        self.major == other.major && self.minor == other.minor
    }

    /// The release this crate links (`okfgraph::VERSION`).
    pub fn linked() -> OkfVersion {
        OkfVersion::parse(LINKED).expect("okfgraph::VERSION is a semver release")
    }
}

impl std::fmt::Display for OkfVersion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

/// One whitespace-separated token as a release, `None` when it is not one.
///
/// `0.18.0-rc.1` reads as `0.18.0`: the tail after a dash is not part of the
/// patch, and a pre-release is still that release for the compatibility check.
fn parse_token(token: &str) -> Option<OkfVersion> {
    let token = token.trim_start_matches('v');
    let mut parts = token.split('.');
    let major = parts.next()?.parse::<u32>().ok()?;
    let minor = parts.next()?.parse::<u32>().ok()?;
    let patch = parts.next().and_then(|part| part.parse::<u32>().ok()).unwrap_or(0);
    Some(OkfVersion { major, minor, patch })
}

/// A probed `okf`: where it is, what it is, and what it can serve.
#[derive(Clone, Debug)]
pub struct OkfBinary {
    pub path: PathBuf,
    pub version: OkfVersion,
    /// `okf-ops/1`. `None` when the binary only printed a version line, which
    /// also means it predates OKF-10 — and with it the token.
    pub contract: Option<String>,
    /// The optional engines it was built with (`embed`, `pdf`, …), from
    /// `--version --json`; empty when the binary is too old to say.
    pub features: Vec<String>,
    /// The ONNX Runtime and LadybugDB it reports, for a status field.
    pub ort: Option<String>,
    pub lbug: Option<String>,
}

impl OkfBinary {
    /// Whether the binary reports an optional engine (OKF-9's rule: Silk
    /// exposes `produce`/`sync` only when the build has the producer).
    pub fn supports(&self, feature: &str) -> bool {
        self.features.iter().any(|have| have == feature)
    }

    /// Whether this is the lean `canette` session server.
    pub fn is_canette(&self) -> bool {
        path_is_canette(&self.path)
    }

    /// `canette` or `okf`: the program name for logs and status rows.
    pub fn program(&self) -> &'static str {
        if self.is_canette() {
            "canette"
        } else {
            "okf"
        }
    }

    /// The version and contract as one line for a status field.
    pub fn describe(&self) -> String {
        match &self.contract {
            Some(contract) => format!("{} {} ({contract})", self.program(), self.version),
            None => format!("{} {}", self.program(), self.version),
        }
    }
}

/// Which binary starts the workspace session database (M1b).
///
/// `Canette` is the preferred lean session-only server; `Okf` is the fallback
/// `okf serve --mode session` when no `canette` was found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SessionServer {
    Canette(PathBuf),
    Okf(PathBuf),
}

impl SessionServer {
    /// The path to run.
    pub fn path(&self) -> &Path {
        match self {
            SessionServer::Canette(path) | SessionServer::Okf(path) => path,
        }
    }

    pub fn is_canette(&self) -> bool {
        matches!(self, SessionServer::Canette(_))
    }

    /// One phrase naming the server and where it was found, for logs.
    pub fn describe(&self) -> String {
        match self {
            SessionServer::Canette(path) => format!("canette at {}", path.display()),
            SessionServer::Okf(path) => format!("okf serve --mode session at {}", path.display()),
        }
    }
}

/// The `okf` Silk must run, resolved per §12.2, or an error listing the three
/// places that were looked in.
pub fn find_okf() -> Result<PathBuf> {
    let explicit = std::env::var_os(ENV).filter(|v| !v.is_empty()).map(PathBuf::from);
    let looked = candidates();
    match resolve(explicit.as_deref(), home_dir().as_deref(), std::env::var_os("PATH").as_deref())? {
        Some(path) => Ok(path),
        None => Err(Error::NoBinary { looked }),
    }
}

/// The `canette` to run, if one is found: `SILK_CANETTE`, the sidecar folder
/// (`~/.weave/silk/bin/canette/`, then `~/.weave/silk/bin/`), then `PATH`.
pub fn find_canette() -> Option<PathBuf> {
    let env_canette = std::env::var_os(CANETTE_ENV).filter(|v| !v.is_empty()).map(PathBuf::from);
    let path_var = std::env::var_os("PATH");
    resolve_named(CANETTE_NAMES, None, env_canette.as_deref(), home_dir().as_deref(), path_var.as_deref())
        .ok()
        .flatten()
}

/// The server for a session database: `canette` if found, else `okf serve
/// --mode session`.
///
/// `explicit_canette` is `DaemonOptions::canette` (a configured path) and
/// `explicit_okf` is `DaemonOptions::exe`; each is tried before the matching
/// environment variable and sidecar places. An explicit path that does not
/// exist fails hard instead of falling through.
pub fn find_session_server(
    explicit_canette: Option<&Path>,
    explicit_okf: Option<&Path>,
) -> Result<SessionServer> {
    let env_canette = std::env::var_os(CANETTE_ENV).filter(|v| !v.is_empty()).map(PathBuf::from);
    let env_okf = std::env::var_os(ENV).filter(|v| !v.is_empty()).map(PathBuf::from);
    let home = home_dir();
    let path_var = std::env::var_os("PATH");
    resolve_session(
        explicit_canette,
        env_canette.as_deref(),
        explicit_okf,
        env_okf.as_deref(),
        home.as_deref(),
        path_var.as_deref(),
    )?
    .ok_or_else(|| Error::NoBinary { looked: session_candidates(explicit_canette, explicit_okf) })
}

/// Every place `okf` could be, in resolution order: the error shows them so a
/// person sees what to install rather than a bare "not found".
pub fn candidates() -> Vec<PathBuf> {
    let mut looked = Vec::new();
    if let Some(explicit) = std::env::var_os(ENV) {
        looked.push(PathBuf::from(explicit));
    }
    if let Some(home) = home_dir() {
        looked.extend(home_binary(&home));
    }
    if let Some(path) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path) {
            for name in BINARY_NAMES {
                looked.push(dir.join(name));
            }
        }
    }
    looked
}

/// Every place a session server could be: `canette` first, then `okf`.
pub fn session_candidates(explicit_canette: Option<&Path>, explicit_okf: Option<&Path>) -> Vec<PathBuf> {
    let mut looked = Vec::new();
    if let Some(explicit) = explicit_canette {
        looked.push(explicit.to_path_buf());
    }
    if let Some(env) = std::env::var_os(CANETTE_ENV) {
        looked.push(PathBuf::from(env));
    }
    if let Some(home) = home_dir() {
        looked.extend(home_binary_named(&home, CANETTE_NAMES[0]));
    }
    if let Some(path) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path) {
            for name in CANETTE_NAMES {
                looked.push(dir.join(name));
            }
        }
    }
    if let Some(explicit) = explicit_okf {
        looked.push(explicit.to_path_buf());
    }
    looked.extend(candidates());
    looked
}

/// The two names a Windows install may use; Unix only has the first.
const BINARY_NAMES: &[&str] = if cfg!(windows) { &["okf.exe", "okf"] } else { &["okf"] };

/// The lean session server's binary names.
const CANETTE_NAMES: &[&str] = if cfg!(windows) { &["canette.exe", "canette"] } else { &["canette"] };

fn path_is_canette(path: &Path) -> bool {
    path.file_stem().and_then(|stem| stem.to_str()).is_some_and(|stem| stem.eq_ignore_ascii_case("canette"))
}

/// The three places, in order. Split out from [`find_okf`] so the order can be
/// tested without touching the process environment.
fn resolve(
    explicit: Option<&Path>,
    home: Option<&Path>,
    path_var: Option<&OsStr>,
) -> Result<Option<PathBuf>> {
    resolve_named(BINARY_NAMES, None, explicit, home, path_var)
}

/// The shared lookup order for one program name: explicit config path, then
/// explicit environment path, then the sidecar folder, then `PATH`.
///
/// An explicit config or environment path that does not exist fails hard rather
/// than silently falling through to another binary, matching `brocart::find_binary`
/// and `silk-models`' plugin discovery.
fn resolve_named(
    names: &[&str],
    config: Option<&Path>,
    env: Option<&Path>,
    home: Option<&Path>,
    path_var: Option<&OsStr>,
) -> Result<Option<PathBuf>> {
    if let Some(path) = config {
        if path.is_file() {
            return Ok(Some(path.to_path_buf()));
        }
        return Err(Error::NoBinary { looked: vec![path.to_path_buf()] });
    }
    if let Some(path) = env {
        if path.is_file() {
            return Ok(Some(path.to_path_buf()));
        }
        return Err(Error::NoBinary { looked: vec![path.to_path_buf()] });
    }
    if let Some(home) = home {
        if let Some(candidate) = home_binary_named(home, names[0]).into_iter().find(|path| path.is_file()) {
            return Ok(Some(candidate));
        }
    }
    let Some(path_var) = path_var else { return Ok(None) };
    for dir in std::env::split_paths(path_var) {
        for name in names {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Ok(Some(candidate));
            }
        }
    }
    Ok(None)
}

/// Choose the session server from explicit inputs, `canette` first, then the
/// `okf` fallback. Split out from [`find_session_server`] so the order and the
/// fallback can be tested without touching the process environment.
fn resolve_session(
    canette_config: Option<&Path>,
    canette_env: Option<&Path>,
    okf_config: Option<&Path>,
    okf_env: Option<&Path>,
    home: Option<&Path>,
    path_var: Option<&OsStr>,
) -> Result<Option<SessionServer>> {
    if let Some(path) = resolve_named(CANETTE_NAMES, canette_config, canette_env, home, path_var)? {
        return Ok(Some(SessionServer::Canette(path)));
    }
    Ok(resolve_named(BINARY_NAMES, okf_config, okf_env, home, path_var)?.map(SessionServer::Okf))
}

/// Where `okf` can be in the sidecar folder, in lookup order.
fn home_binary(home: &Path) -> Vec<PathBuf> {
    home_binary_named(home, BINARY_NAMES[0])
}

/// Where *name* can be in the sidecar folder, in lookup order: Weave's
/// installer layout first (`weave-dev sidecar install` puts each sidecar and
/// the libraries it needs in its own folder, `bin/<stem>/<name>`), then a
/// binary dropped straight into `bin/`.
fn home_binary_named(home: &Path, name: &str) -> Vec<PathBuf> {
    let bin = home.join(".weave").join("silk").join("bin");
    let stem = Path::new(name).file_stem().map(|stem| stem.to_os_string()).unwrap_or_default();
    vec![bin.join(stem).join(name), bin.join(name)]
}

fn home_dir() -> Option<PathBuf> {
    crate::paths::home_dir()
}

/// Ask `binary` which release it is, and refuse it when that is not the release
/// this crate links.
pub async fn probe(binary: &Path) -> Result<OkfBinary> {
    let (stdout, stderr) = run_version(binary, &["--version", "--json"]).await;
    if let Some((version, rest)) = parse_version_json(&stdout) {
        check_release(binary, version)?;
        if let Some(contract) = &rest.contract {
            if !okfgraph::meta::ops::contract_compatible(contract) {
                return Err(Error::VersionMismatch {
                    path: binary.to_path_buf(),
                    found: format!("{} ({contract})", rest.raw_version),
                    expected: LINKED,
                });
            }
        }
        return Ok(OkfBinary {
            path: binary.to_path_buf(),
            version,
            contract: rest.contract,
            features: rest.features,
            ort: rest.ort,
            lbug: rest.lbug,
        });
    }
    // No JSON: either the flag is not known (0.17 and older) or the binary
    // answered the plain form anyway. Ask the plain form explicitly.
    let mut text = if stdout.trim().is_empty() { stderr } else { stdout };
    if OkfVersion::parse(&text).is_none() {
        let (stdout, stderr) = run_version(binary, &["--version"]).await;
        text = format!("{stdout}\n{stderr}");
    }
    let Some(version) = OkfVersion::parse(&text) else {
        return Err(Error::VersionUnreadable { path: binary.to_path_buf(), detail: one_line(&text) });
    };
    check_release(binary, version)?;
    Ok(OkfBinary {
        path: binary.to_path_buf(),
        version,
        contract: None,
        features: Vec::new(),
        ort: None,
        lbug: None,
    })
}

fn check_release(binary: &Path, version: OkfVersion) -> Result<()> {
    if version.compatible(OkfVersion::linked()) {
        return Ok(());
    }
    Err(Error::VersionMismatch { path: binary.to_path_buf(), found: version.to_string(), expected: LINKED })
}

/// Run the binary with `args` from its own directory (a Windows build looks for
/// its DLLs beside itself, not beside Silk), capturing both streams.
async fn run_version(binary: &Path, args: &[&str]) -> (String, String) {
    let mut command = tokio::process::Command::new(binary);
    command.args(args);
    command.stdin(std::process::Stdio::null());
    command.stdout(std::process::Stdio::piped());
    command.stderr(std::process::Stdio::piped());
    if let Some(parent) = binary.parent() {
        command.current_dir(parent);
    }
    let spawned = command.output();
    match tokio::time::timeout(PROBE_TIMEOUT, spawned).await {
        Ok(Ok(output)) => (
            String::from_utf8_lossy(&output.stdout).into_owned(),
            String::from_utf8_lossy(&output.stderr).into_owned(),
        ),
        // A binary that will not answer is reported as unreadable by the
        // caller, with whatever text we have (nothing).
        _ => (String::new(), String::new()),
    }
}

/// What `okf --version --json` says apart from the version (OKF-10).
#[derive(Default)]
struct VersionRest {
    raw_version: String,
    contract: Option<String>,
    features: Vec<String>,
    ort: Option<String>,
    lbug: Option<String>,
}

/// The version and the rest of OKF-10's JSON line, `None` when the text is not
/// that shape.
fn parse_version_json(text: &str) -> Option<(OkfVersion, VersionRest)> {
    let start = text.find('{')?;
    let end = text.rfind('}')?;
    let value: serde_json::Value = serde_json::from_str(text.get(start..=end)?).ok()?;
    let raw = value.get("version")?.as_str()?;
    let version = OkfVersion::parse(raw)?;
    let strings = |key: &str| -> Vec<String> {
        value
            .get(key)
            .and_then(|v| v.as_array())
            .map(|items| items.iter().filter_map(|item| item.as_str().map(str::to_string)).collect())
            .unwrap_or_default()
    };
    let rest = VersionRest {
        raw_version: raw.to_string(),
        contract: value.get("contract").and_then(|v| v.as_str()).map(str::to_string),
        features: strings("features"),
        ort: value.get("ort").and_then(|v| v.as_str()).map(str::to_string),
        lbug: value.get("lbug").and_then(|v| v.as_str()).map(str::to_string),
    };
    Some((version, rest))
}

fn one_line(text: &str) -> String {
    let line = text.lines().find(|line| !line.trim().is_empty()).unwrap_or("").trim().to_string();
    if line.len() > 200 {
        format!("{}…", &line[..200])
    } else if line.is_empty() {
        "it printed nothing".to_string()
    } else {
        line
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_version_line_is_read_wherever_the_number_sits() {
        assert_eq!(OkfVersion::parse("okf 0.18.0"), Some(OkfVersion { major: 0, minor: 18, patch: 0 }));
        assert_eq!(OkfVersion::parse("0.18.0\n"), Some(OkfVersion { major: 0, minor: 18, patch: 0 }));
        assert_eq!(OkfVersion::parse("okf version 0.18.0 (2026-11-30)").unwrap().minor, 18);
        assert_eq!(OkfVersion::parse("okf v0.18.2").unwrap().patch, 2);
        assert_eq!(OkfVersion::parse("okf 0.18.0-rc.1").unwrap().patch, 0);
        assert_eq!(OkfVersion::parse("okf release b12345"), None);
        assert_eq!(OkfVersion::parse(""), None);
    }

    #[test]
    fn a_compatible_release_matches_on_major_and_minor() {
        let linked = OkfVersion::linked();
        assert_eq!(linked.to_string(), LINKED);
        assert!(OkfVersion { patch: linked.patch + 7, ..linked }.compatible(linked), "a patch bump is fine");
        assert!(!OkfVersion { minor: linked.minor - 1, ..linked }.compatible(linked), "0.17 has no token");
        assert!(!OkfVersion { major: linked.major + 1, ..linked }.compatible(linked));
    }

    #[test]
    fn the_json_line_is_read_whole() {
        let text = format!(
            r#"{{
            "version": "{LINKED}",
            "contract": "okf-ops/1",
            "features": ["embed", "external", "vision", "pdf", "producer-sqlite"],
            "ort": "1.31.1",
            "lbug": "0.23.1"
        }}"#
        );
        let (version, rest) = parse_version_json(&text).unwrap();
        assert_eq!(version, OkfVersion::linked());
        assert_eq!(rest.contract.as_deref(), Some("okf-ops/1"));
        assert!(rest.features.contains(&"producer-sqlite".to_string()));
        assert_eq!(rest.ort.as_deref(), Some("1.31.1"));
        assert_eq!(rest.lbug.as_deref(), Some("0.23.1"));
        assert_eq!(rest.raw_version, LINKED);
        assert!(parse_version_json("okf 0.18.0").is_none());
        assert!(parse_version_json(r#"{"version": "not a version"}"#).is_none());
    }

    #[test]
    fn resolution_takes_the_three_places_in_order() {
        let dir = tempfile::TempDir::new().unwrap();
        let home = dir.path().join("home");
        let bin_dir = home.join(".weave").join("silk").join("bin");
        std::fs::create_dir_all(&bin_dir).unwrap();
        let home_okf = bin_dir.join(BINARY_NAMES[0]);
        std::fs::write(&home_okf, b"").unwrap();

        let on_path = dir.path().join("pathdir");
        std::fs::create_dir_all(&on_path).unwrap();
        let path_okf = on_path.join(BINARY_NAMES[0]);
        std::fs::write(&path_okf, b"").unwrap();
        let path_var = std::env::join_paths([&on_path]).unwrap();

        // The environment variable wins over both.
        let explicit = dir.path().join("chosen-okf");
        std::fs::write(&explicit, b"").unwrap();
        assert_eq!(resolve(Some(&explicit), Some(&home), Some(&path_var)).unwrap(), Some(explicit.clone()));
        // An explicit path that names nothing fails hard instead of falling through.
        let missing = dir.path().join("no-such-okf");
        let err = resolve(Some(&missing), Some(&home), Some(&path_var)).unwrap_err();
        assert!(matches!(err, Error::NoBinary { looked } if looked == vec![missing]));
        // Without the installed one, PATH answers.
        std::fs::remove_file(&home_okf).unwrap();
        assert_eq!(resolve(None, Some(&home), Some(&path_var)).unwrap(), Some(path_okf));
        // Nowhere at all.
        std::fs::remove_dir_all(&on_path).unwrap();
        assert_eq!(resolve(None, Some(&home), Some(&path_var)).unwrap(), None);
        assert_eq!(resolve(None, None, None).unwrap(), None);
    }

    #[test]
    fn the_sidecar_folder_layout_of_weaves_installer_is_found_first() {
        // `weave-dev sidecar install` puts each sidecar in its own folder with
        // the libraries it needs: `bin/okf/okf[.exe]`, `bin/canette/canette[.exe]`.
        // A second home for the flat layout: on Unix the folder `bin/okf/` and
        // a flat binary `bin/okf` are the same path and cannot coexist.
        let dir = tempfile::TempDir::new().unwrap();
        let home = dir.path().join("home");
        let bin = home.join(".weave").join("silk").join("bin");
        let installed_okf = bin.join("okf").join(BINARY_NAMES[0]);
        let installed_canette = bin.join("canette").join(CANETTE_NAMES[0]);
        let flat_home = dir.path().join("flat");
        let flat_okf = flat_home.join(".weave").join("silk").join("bin").join(BINARY_NAMES[0]);
        for file in [&installed_okf, &installed_canette, &flat_okf] {
            std::fs::create_dir_all(file.parent().unwrap()).unwrap();
            std::fs::write(file, b"").unwrap();
        }
        assert_eq!(resolve(None, Some(&home), None).unwrap(), Some(installed_okf.clone()));
        assert_eq!(
            resolve_session(None, None, None, None, Some(&home), None).unwrap(),
            Some(SessionServer::Canette(installed_canette.clone()))
        );
        // A binary dropped straight into `bin/` still answers.
        assert_eq!(resolve(None, Some(&flat_home), None).unwrap(), Some(flat_okf));
        // Without any canette, the installed okf is the session fallback.
        std::fs::remove_dir_all(bin.join("canette")).unwrap();
        assert_eq!(
            resolve_session(None, None, None, None, Some(&home), None).unwrap(),
            Some(SessionServer::Okf(installed_okf))
        );
    }

    #[test]
    fn the_candidate_list_names_all_three_places() {
        let looked = candidates();
        assert!(!looked.is_empty(), "PATH alone gives candidates");
        assert!(looked.iter().all(|path| path.file_name().is_some()));
    }

    #[test]
    fn session_lookup_prefers_canette_and_falls_back_to_okf() {
        let dir = tempfile::TempDir::new().unwrap();
        let home = dir.path().join("home");
        let sidecar = home.join(".weave").join("silk").join("bin");
        std::fs::create_dir_all(&sidecar).unwrap();
        let home_canette = sidecar.join(CANETTE_NAMES[0]);
        let home_okf = sidecar.join(BINARY_NAMES[0]);
        let path_dir = dir.path().join("pathdir");
        std::fs::create_dir_all(&path_dir).unwrap();
        let path_canette = path_dir.join(CANETTE_NAMES[0]);
        let path_okf = path_dir.join(BINARY_NAMES[0]);
        let path_var = std::env::join_paths([&path_dir]).unwrap();
        let config_canette = dir.path().join("chosen-canette");
        let env_canette = dir.path().join("env-canette");
        let config_okf = dir.path().join("chosen-okf");
        let env_okf = dir.path().join("env-okf");
        for file in [&config_canette, &env_canette, &config_okf, &env_okf] {
            std::fs::write(file, b"").unwrap();
        }

        // Config canette > env canette > sidecar canette > PATH canette.
        std::fs::write(&home_canette, b"").unwrap();
        std::fs::write(&path_canette, b"").unwrap();
        assert_eq!(
            resolve_session(
                Some(&config_canette),
                Some(&env_canette),
                Some(&config_okf),
                Some(&env_okf),
                Some(&home),
                Some(&path_var),
            )
            .unwrap(),
            Some(SessionServer::Canette(config_canette.clone()))
        );
        assert_eq!(
            resolve_session(
                None,
                Some(&env_canette),
                Some(&config_okf),
                Some(&env_okf),
                Some(&home),
                Some(&path_var),
            )
            .unwrap(),
            Some(SessionServer::Canette(env_canette.clone()))
        );
        assert_eq!(
            resolve_session(None, None, Some(&config_okf), Some(&env_okf), Some(&home), Some(&path_var))
                .unwrap(),
            Some(SessionServer::Canette(home_canette.clone()))
        );
        std::fs::remove_file(&home_canette).unwrap();
        assert_eq!(
            resolve_session(None, None, Some(&config_okf), Some(&env_okf), Some(&home), Some(&path_var))
                .unwrap(),
            Some(SessionServer::Canette(path_canette.clone()))
        );

        // An explicit missing canette fails hard instead of falling through.
        std::fs::remove_file(&path_canette).unwrap();
        let missing_canette = dir.path().join("missing-canette");
        let err = resolve_session(
            Some(&missing_canette),
            None,
            Some(&config_okf),
            Some(&env_okf),
            Some(&home),
            Some(&path_var),
        )
        .unwrap_err();
        assert!(
            matches!(err, Error::NoBinary { looked } if looked == vec![missing_canette]),
            "a missing explicit canette fails hard"
        );
        // No canette anywhere: fall back to okf, in the same order.
        assert_eq!(
            resolve_session(None, None, Some(&config_okf), Some(&env_okf), Some(&home), Some(&path_var))
                .unwrap()
                .map(|server| (server.is_canette(), server.path().to_path_buf())),
            Some((false, config_okf.clone())),
        );
        std::fs::write(&home_okf, b"").unwrap();
        std::fs::write(&path_okf, b"").unwrap();
        assert_eq!(
            resolve_session(None, None, Some(&config_okf), Some(&env_okf), Some(&home), Some(&path_var))
                .unwrap(),
            Some(SessionServer::Okf(config_okf.clone()))
        );
        assert_eq!(
            resolve_session(None, None, None, Some(&env_okf), Some(&home), Some(&path_var)).unwrap(),
            Some(SessionServer::Okf(env_okf.clone()))
        );
        std::fs::remove_file(&env_okf).unwrap();
        assert_eq!(
            resolve_session(None, None, None, None, Some(&home), Some(&path_var)).unwrap(),
            Some(SessionServer::Okf(home_okf.clone()))
        );
        std::fs::remove_file(&home_okf).unwrap();
        assert_eq!(
            resolve_session(None, None, None, None, Some(&home), Some(&path_var)).unwrap(),
            Some(SessionServer::Okf(path_okf.clone()))
        );
        std::fs::remove_file(&path_okf).unwrap();
        assert_eq!(resolve_session(None, None, None, None, Some(&home), Some(&path_var)).unwrap(), None);
        assert_eq!(resolve_session(None, None, None, None, None, None).unwrap(), None);
    }

    #[test]
    fn a_session_binary_is_described_by_its_program_name() {
        assert!(path_is_canette(Path::new("/opt/bin/canette")));
        assert!(path_is_canette(Path::new("C:/bin/canette.exe")));
        assert!(!path_is_canette(Path::new("/usr/bin/okf")));
    }

    #[test]
    fn a_missing_binary_says_where_it_looked() {
        let err = Error::NoBinary { looked: candidates() };
        assert!(err.fix().contains("SILK_OKF"));
    }

    #[test]
    fn a_binary_that_answers_nothing_is_unreadable() {
        let err = Error::VersionUnreadable {
            path: PathBuf::from("/nope/okf"),
            detail: "it printed nothing".into(),
        };
        assert!(err.to_string().contains("would not say"));
        assert!(err.fix().contains("--version"));
    }

    #[test]
    fn a_binary_of_another_release_is_refused() {
        let err = Error::VersionMismatch {
            path: PathBuf::from("/usr/bin/okf"),
            found: "0.17.0".into(),
            expected: LINKED,
        };
        assert_eq!(err.category(), Some(okfgraph::error::ErrorCategory::Unavailable));
        assert!(err.fix().starts_with(&format!("use an okf built from okfgraph {LINKED}")));
    }

    #[test]
    fn a_probed_binary_reports_its_features() {
        let binary = OkfBinary {
            path: PathBuf::from("okf"),
            version: OkfVersion::linked(),
            contract: Some("okf-ops/1".into()),
            features: vec!["producer-sqlite".into()],
            ort: None,
            lbug: None,
        };
        assert!(binary.supports("producer-sqlite"));
        assert!(!binary.supports("pdf"));
        assert_eq!(binary.describe(), format!("okf {LINKED} (okf-ops/1)"));
    }
}
