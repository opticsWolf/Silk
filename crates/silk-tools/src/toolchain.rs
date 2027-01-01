// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Configured toolchains as structured tools (Python `toolchains.py`).
//!
//! A toolchain is a probed executable ([`ToolchainEnv`]); tools come from
//! declarative [`CommandSpec`] packs. The model varies only whitelisted
//! parameters: the executable and the argument skeleton live in the tool,
//! and `path` parameters go through the sandbox.
//!
//! Every run goes through [`silk_sandbox::process`]: a scrubbed
//! environment, a working directory pinned to the sandbox root, bounded
//! output, and the whole process tree killed on a timeout or a forced
//! stop. A spec that may write takes the root's gate exclusively for the
//! run, so a formatter never interleaves with an `edit_file` (G19).
//! These tools run real processes, so their floor is `Process`.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use serde_json::{json, Map, Value as J};

use silk_core::{Floor, FnTool, Risk, RunControl, StopLevel, Tool};
use silk_sandbox::process::{self, ChildSpec, SpawnPolicy};
use silk_sandbox::{Access, PathLocks, Sandbox};

use crate::toolchain_rules::{ToolchainRules, DEFAULT_TIME_LIMIT_MIN};
use crate::util::Args;

/// A resolved, probed executable.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ToolchainEnv {
    pub id: String,
    pub executable: PathBuf,
    pub version: String,
    pub label: String,
    /// Extra variables the Toolchain node configured; handed over as is.
    pub env: Vec<(String, String)>,
    /// What the Toolchain node lets agents do with it.
    pub rules: ToolchainRules,
}

impl ToolchainEnv {
    /// One entry of a `toolchains` wire, or nothing when it names no program.
    pub fn from_value(value: &J) -> Option<ToolchainEnv> {
        let text = |name: &str| value.get(name).and_then(J::as_str).unwrap_or_default().trim().to_string();
        let (id, executable) = (text("id"), text("executable"));
        if id.is_empty() || executable.is_empty() {
            return None;
        }
        Some(ToolchainEnv {
            id,
            executable: executable.into(),
            version: text("version"),
            label: text("label"),
            env: Vec::new(),
            rules: ToolchainRules::from_settings(value.get("settings").unwrap_or(&J::Null)),
        })
    }

    pub fn describe(&self) -> String {
        let label = if self.label.is_empty() { &self.id } else { &self.label };
        let version = if self.version.is_empty() { "version unknown" } else { &self.version };
        format!("{label} ({version})")
    }
}

/// `(id, executable names, version arguments)`.
pub const KNOWN_TOOLCHAINS: [(&str, &[&str], &[&str]); 8] = [
    ("python", &["python", "python3"], &["--version"]),
    ("ruff", &["ruff"], &["--version"]),
    ("weave_lint", &["weave-lint", "weave_lint"], &["--help"]),
    ("mypy", &["mypy"], &["--version"]),
    ("radon", &["radon"], &["--version"]),
    ("maturin", &["maturin"], &["--version"]),
    ("cargo", &["cargo"], &["--version"]),
    ("git", &["git"], &["--version"]),
];

/// `shutil.which`: an executable path, or a name looked up on `PATH`.
pub fn which(name: &str) -> Option<PathBuf> {
    let p = Path::new(name);
    let exts: Vec<String> = if cfg!(windows) {
        std::env::var("PATHEXT")
            .unwrap_or_else(|_| ".COM;.EXE;.BAT;.CMD".into())
            .split(';')
            .filter(|e| !e.is_empty())
            .map(str::to_lowercase)
            .collect()
    } else {
        vec![]
    };
    let candidates = |base: &Path| -> Vec<PathBuf> {
        let mut v = vec![base.to_path_buf()];
        v.extend(exts.iter().map(|e| PathBuf::from(format!("{}{e}", base.display()))));
        v
    };
    let exists = |c: &PathBuf| c.is_file();
    if p.components().count() > 1 || p.is_absolute() {
        return candidates(p).into_iter().find(exists);
    }
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path).flat_map(|d| candidates(&d.join(name))).find(exists)
}

/// Locate and version-probe a toolchain.
pub async fn probe(kind: &str, executable: Option<&str>) -> Result<ToolchainEnv, String> {
    let Some((_, names, version_args)) = KNOWN_TOOLCHAINS.iter().find(|(k, _, _)| *k == kind) else {
        let mut known: Vec<&str> = KNOWN_TOOLCHAINS.iter().map(|(k, _, _)| *k).collect();
        known.sort();
        return Err(format!("Unknown toolchain '{kind}'. Known: {}", known.join(", ")));
    };
    let exe = match executable.map(str::trim).filter(|e| !e.is_empty()) {
        Some(e) => which(e).ok_or_else(|| format!("Executable not found: {e}"))?,
        None => names
            .iter()
            .find_map(|n| which(n))
            .ok_or_else(|| format!("'{kind}' not found on PATH — set an explicit executable."))?,
    };
    let args: Vec<String> = version_args.iter().map(|s| s.to_string()).collect();
    // Fail-closed: a probe is still a command an agent's run started (A5.4).
    let mut spec =
        ChildSpec::new(&exe, args.clone(), std::env::temp_dir()).with_policy(SpawnPolicy::FailClosed);
    spec.timeout = Duration::from_secs(10);
    let out = process::run(&spec, std::future::pending())
        .await
        .map_err(|e| format!("Probing '{}' failed: {e}", exe.display()))?;
    if out.timed_out {
        return Err(format!("Probing '{}' failed: timed out after 10 seconds", exe.display()));
    }
    if out.code != Some(0) {
        let text = if out.stderr.trim().is_empty() { &out.stdout } else { &out.stderr };
        return Err(format!(
            "'{} {}' exited {}: {}",
            exe.display(),
            args.join(" "),
            out.code.map_or("?".into(), |c| c.to_string()),
            crate::util::chars(text.trim(), 200)
        ));
    }
    let text = if out.stdout.trim().is_empty() { &out.stderr } else { &out.stdout };
    let version = text.trim().lines().next().unwrap_or_default().to_string();
    Ok(ToolchainEnv { id: kind.into(), executable: exe, version, label: kind.into(), ..Default::default() })
}

/// The type of a model-controllable parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParamType {
    Str,
    Int,
    Bool,
    Path,
    /// A list of strings; a flagged parameter gives its flag to every item.
    List,
}

#[derive(Clone, Debug)]
pub struct ParamSpec {
    pub name: &'static str,
    pub ty: ParamType,
    pub description: &'static str,
    pub required: bool,
    pub default: J,
    /// `None` is positional; `Some("--flag")` is flagged.
    pub flag: Option<&'static str>,
}

#[derive(Clone, Debug)]
pub struct CommandSpec {
    pub tool_name: &'static str,
    pub toolchain_id: &'static str,
    pub description: &'static str,
    pub base_args: Vec<&'static str>,
    pub params: Vec<ParamSpec>,
    pub timeout_s: f64,
    pub output_limit: usize,
    pub writes_files: bool,
    pub floor: Floor,
    /// Its own risk level when the floor's default is wrong.
    pub risk: Option<Risk>,
    pub always_ask: bool,
    /// Extra environment variables this command always runs with.
    pub env: Vec<(&'static str, &'static str)>,
}

impl CommandSpec {
    /// This command's risk: its own level, else the floor's default.
    pub fn risk(&self) -> Risk {
        self.risk.unwrap_or_else(|| Risk::from_floor(self.floor))
    }
}

fn p(
    name: &'static str,
    ty: ParamType,
    default: J,
    flag: Option<&'static str>,
    description: &'static str,
) -> ParamSpec {
    ParamSpec { name, ty, description, required: false, default, flag }
}

fn path_param() -> ParamSpec {
    p("path", ParamType::Path, json!("."), None, "File or directory to operate on, inside the sandbox.")
}

fn spec(
    tool_name: &'static str,
    toolchain_id: &'static str,
    description: &'static str,
    base_args: &[&'static str],
    params: Vec<ParamSpec>,
    timeout_s: f64,
    writes_files: bool,
) -> CommandSpec {
    CommandSpec {
        tool_name,
        toolchain_id,
        description,
        base_args: base_args.to_vec(),
        params,
        timeout_s,
        output_limit: 24_000,
        writes_files,
        floor: Floor::Process,
        risk: None,
        always_ask: false,
        env: Vec::new(),
    }
}

/// How long a command that compiles or tests a project may take, unless the
/// Toolchain node's "Time limit" says otherwise.
pub const LONG_TIMEOUT_S: f64 = DEFAULT_TIME_LIMIT_MIN as f64 * 60.0;

/// The ids of the built-in packs.
pub const PACKS: &[&str] = &["cargo", "git", "maturin", "mypy", "python", "radon", "ruff", "weave_lint"];

/// Whether *name* is a command of one of the built-in packs.
pub fn is_command(name: &str) -> bool {
    PACKS.iter().any(|id| spec_pack(id).iter().any(|spec| spec.tool_name == name))
}

/// The risk of the named toolchain command, when it is one; a duplicate
/// toolchain's `_2`, `_3` suffix names the same command.
pub fn risk_of(name: &str) -> Option<Risk> {
    let mut candidate = name;
    loop {
        for id in PACKS {
            if let Some(spec) = spec_pack(id).into_iter().find(|spec| spec.tool_name == candidate) {
                return Some(spec.risk());
            }
        }
        let (first, suffix) = candidate.rsplit_once('_')?;
        if suffix.parse::<u32>().is_err() {
            return None;
        }
        candidate = first;
    }
}

/// The built-in packs, by toolchain id (Python `SPEC_PACKS`).
pub fn spec_pack(id: &str) -> Vec<CommandSpec> {
    use ParamType::*;
    let check = |d| p("check", Bool, json!(false), Some("--check"), d);
    let rated = |risk: Risk, spec: CommandSpec| CommandSpec { risk: Some(risk), ..spec };
    match id {
        // Any code at all, so an answer covers one snippet and no other.
        "python" => vec![CommandSpec { always_ask: true, ..rated(Risk::High, spec(
            "run_python",
            "python",
            "Execute a Python code snippet with the configured interpreter (isolated mode, cwd = sandbox root). Use print() to produce output. The code runs as a real process — request this tool only when computation or library access is genuinely needed.",
            &["-I", "-c"],
            vec![ParamSpec { required: true, ..p("code", Str, J::Null, None, "Python source code to execute.") }],
            60.0,
            true,
        )) }],
        "ruff" => vec![
            rated(Risk::Low, spec("ruff_check", "ruff", "Lint Python files with ruff (no fixes applied).", &["check", "--no-fix", "--output-format=concise"], vec![path_param()], 120.0, false)),
            rated(Risk::Low, spec("ruff_format", "ruff", "Format Python files with ruff. With check=true only reports what would change.", &["format"], vec![path_param(), check("Only check, do not rewrite files.")], 120.0, true)),
        ],
        "weave_lint" => vec![rated(Risk::Low, spec(
            "weave_lint_check",
            "weave_lint",
            "Check Weave node and widget classes: port declarations, state versioning (WV520-WV522), and the node/widget contract. Run this before loading any suite you wrote -- a state-version finding means saved graphs would not survive the load, and the load will be refused.",
            &["--no-color"],
            vec![
                path_param(),
                p("select", Str, json!(""), Some("--select"), "Only these codes, e.g. 'WV521'."),
                p("fmt", Str, json!("line"), Some("--format"), "human | line | json | github."),
            ],
            300.0,
            false,
        ))],
        "mypy" => vec![rated(Risk::Low, spec("mypy_check", "mypy", "Static type-check Python files with mypy.", &[], vec![path_param()], 300.0, false))],
        "radon" => vec![
            rated(Risk::Low, spec("radon_cc", "radon", "Cyclomatic complexity report (radon cc).", &["cc", "-s", "-a"], vec![path_param()], 120.0, false)),
            rated(Risk::Low, spec("radon_mi", "radon", "Maintainability index report (radon mi).", &["mi", "-s"], vec![path_param()], 120.0, false)),
        ],
        "maturin" => vec![
            spec("maturin_develop", "maturin", "Build the Rust crate and install it into the current Python environment (maturin develop).", &["develop"], vec![p("release", Bool, json!(false), Some("--release"), "Build with optimizations.")], LONG_TIMEOUT_S, true),
            spec("maturin_build", "maturin", "Build release wheels (maturin build).", &["build"], vec![p("release", Bool, json!(true), Some("--release"), "Build with optimizations.")], LONG_TIMEOUT_S, true),
        ],
        "git" => {
            let mut fetch = spec(
                "git_fetch",
                "git",
                "Fetch from a Git remote (default origin). With prune=true, delete remote-tracking branches that no longer exist on the remote.",
                &["fetch"],
                vec![
                    p(
                        "prune",
                        Bool,
                        json!(false),
                        Some("--prune"),
                        "Delete remote-tracking branches that no longer exist on the remote.",
                    ),
                    p(
                        "remote",
                        Str,
                        json!("origin"),
                        None,
                        "Remote name or repository URL to fetch from (default origin).",
                    ),
                ],
                300.0,
                true,
            );
            fetch.floor = Floor::External;
            fetch.risk = Some(Risk::Medium);
            fetch.env = vec![("GIT_TERMINAL_PROMPT", "0")];
            let mut push = spec(
                "git_push",
                "git",
                "Push one branch to a Git remote. Always asks first and never force-pushes, deletes, pushes tags or mirrors, or changes any other ref.",
                // Whatever the person's own git config says, only the branch
                // they were asked about goes out.
                &["push", "--no-follow-tags", "--recurse-submodules=no"],
                vec![
                    p(
                        "set_upstream",
                        Bool,
                        json!(false),
                        Some("--set-upstream"),
                        "Set the upstream branch for the pushed branch.",
                    ),
                    p("remote", Str, json!("origin"), None, "Remote name or repository URL to push to (default origin)."),
                    ParamSpec {
                        required: true,
                        ..p(
                            "branch",
                            Str,
                            J::Null,
                            None,
                            "Branch to push. It is always pushed as refs/heads/<branch>:refs/heads/<branch>.",
                        )
                    },
                ],
                300.0,
                true,
            );
            push.floor = Floor::External;
            push.risk = Some(Risk::High);
            push.always_ask = true;
            push.env = vec![("GIT_TERMINAL_PROMPT", "0")];
            vec![fetch, push]
        }
        "cargo" => {
            let package = || {
                p(
                    "package",
                    List,
                    json!([]),
                    Some("--package"),
                    "Package to act on instead of the default; repeat for more. Name the package you changed.",
                )
            };
            let workspace = |flag: &'static str| {
                p(
                    "workspace",
                    Bool,
                    json!(false),
                    Some(flag),
                    "Use the whole workspace instead of the default package. Cannot be combined with package.",
                )
            };
            let features_and_locking = || {
                vec![
                    p(
                        "features",
                        List,
                        json!([]),
                        Some("--features"),
                        "Features to enable, e.g. the feature you changed.",
                    ),
                    p(
                        "all_features",
                        Bool,
                        json!(false),
                        Some("--all-features"),
                        "Enable every feature of the selected packages.",
                    ),
                    p(
                        "no_default_features",
                        Bool,
                        json!(false),
                        Some("--no-default-features"),
                        "Do not enable the default feature set.",
                    ),
                    p(
                        "locked",
                        Bool,
                        json!(false),
                        Some("--locked"),
                        "Require Cargo.lock to stay unchanged (--locked).",
                    ),
                    p(
                        "target_dir",
                        Path,
                        json!(""),
                        Some("--target-dir"),
                        "Build folder (--target-dir). The default is right in nearly all cases; another folder must be writable and belong to this project.",
                    ),
                ]
            };
            let full = |workspace_flag: &'static str| {
                let mut params = vec![package(), workspace(workspace_flag)];
                params.extend(features_and_locking());
                params
            };
            let mut build_params = vec![p(
                "release",
                Bool,
                json!(false),
                Some("--release"),
                "Build with optimizations.",
            )];
            build_params.extend(full("--workspace"));
            let mut test_params = full("--workspace");
            test_params.push(p("test_filter", Str, json!(""), None, "Optional test name filter."));
            let mut fmt_params = vec![package(), workspace("--all")];
            fmt_params.push(check("Only check, do not rewrite files."));
            vec![
                rated(
                    Risk::Medium,
                    spec(
                        "cargo_check",
                        "cargo",
                        "Type-check the Rust crate (cargo check).",
                        &["check", "--message-format=short"],
                        full("--workspace"),
                        LONG_TIMEOUT_S,
                        true,
                    ),
                ),
                rated(
                    Risk::Medium,
                    spec(
                        "cargo_build",
                        "cargo",
                        "Compile the Rust crate (cargo build).",
                        &["build", "--message-format=short"],
                        build_params,
                        LONG_TIMEOUT_S,
                        true,
                    ),
                ),
                rated(
                    Risk::Medium,
                    spec(
                        "cargo_test",
                        "cargo",
                        "Run the Rust test suite (cargo test).",
                        &["test"],
                        test_params,
                        LONG_TIMEOUT_S,
                        true,
                    ),
                ),
                rated(
                    Risk::Medium,
                    spec(
                        "cargo_clippy",
                        "cargo",
                        "Lint the Rust crate (cargo clippy).",
                        &["clippy", "--message-format=short"],
                        full("--workspace"),
                        LONG_TIMEOUT_S,
                        true,
                    ),
                ),
                rated(
                    Risk::Low,
                    spec(
                        "cargo_fmt",
                        "cargo",
                        "Format the Rust crate (cargo fmt). With check=true only reports what would change.",
                        &["fmt"],
                        fmt_params,
                        120.0,
                        true,
                    ),
                ),
            ]
        }
        _ => vec![],
    }
}

/// The marker a cargo build folder carries to say which project it belongs to.
const TARGET_MARKER: &str = ".silk-cargo-target";

/// A cargo value is a name, never another option.
fn check_cargo_value(param: &str, value: &str) -> Result<(), String> {
    let ok = match param {
        "package" => {
            let mut chars = value.chars();
            matches!(chars.next(), Some(c) if c.is_ascii_alphanumeric() || c == '_')
                && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
        }
        "features" => {
            !value.is_empty()
                && !value.starts_with('-')
                && value.chars().all(|c| {
                    c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '+' | '.' | '/' | '?' | ':')
                })
        }
        "test_filter" => !value.starts_with('-') && !value.chars().any(char::is_control),
        _ => true,
    };
    if ok {
        Ok(())
    } else {
        Err(format!("invalid {param} value '{value}': give a plain name, not a path, option or flag"))
    }
}

/// A git remote argument is a name or URL, never an option-like value.
pub(crate) fn check_git_remote(value: &str) -> Result<(), String> {
    if value.is_empty() {
        return Err("invalid remote value '': give a remote name or URL".to_string());
    }
    if value.starts_with('-') {
        return Err(format!("invalid remote value '{value}': a remote may not start with '-'"));
    }
    if value.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err(format!("invalid remote value '{value}': it contains whitespace or a control character"));
    }
    Ok(())
}

/// A branch name that cannot become an option or a refspec, and follows Git's
/// basic ref-name rules. Push always writes `refs/heads/<branch>` on both sides.
pub(crate) fn check_git_branch(value: &str) -> Result<(), String> {
    if value.is_empty() {
        return Err("invalid branch name '': the branch name is empty".to_string());
    }
    if value.starts_with('-') || value.starts_with('+') {
        return Err(format!("invalid branch name '{value}': a branch name may not start with '+' or '-'"));
    }
    if value.contains(':') {
        return Err(format!("invalid branch name '{value}': a branch name may not contain ':'"));
    }
    if value.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err(format!("invalid branch name '{value}': it contains whitespace or a control character"));
    }
    if value == "@"
        || value.contains("..")
        || value.contains("@{")
        || value.starts_with('/')
        || value.ends_with('/')
        || value.ends_with('.')
        || value.contains("//")
        || value.chars().any(|c| matches!(c, '~' | '^' | '?' | '*' | '[' | '\\'))
    {
        return Err(format!("invalid branch name '{value}': Git does not allow it as a branch name"));
    }
    Ok(())
}

fn check_value(toolchain: &str, param: &str, value: &str) -> Result<(), String> {
    if toolchain == "git" {
        match param {
            "remote" => check_git_remote(value),
            "branch" => check_git_branch(value),
            _ => Ok(()),
        }
    } else {
        check_cargo_value(param, value)
    }
}

/// Whether a target folder holds cargo output from a run without our marker.
fn has_cargo_output(dir: &Path) -> bool {
    let Ok(entries) = fs::read_dir(dir) else { return false };
    entries.flatten().any(|entry| {
        let name = entry.file_name().to_string_lossy().into_owned();
        matches!(name.as_str(), ".rustc_info.json" | "CACHEDIR.TAG" | "debug" | "release" | "doc")
            || name.starts_with(".rustc")
            || entry.path().join(".fingerprint").is_dir()
            || entry.path().join(".cargo-lock").is_file()
    })
}

fn read_target_marker(path: &Path) -> Result<Option<String>, String> {
    match fs::read_to_string(path) {
        Ok(text) => Ok(Some(text.trim().to_string())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("cannot read build folder marker '{}': {e}", path.display())),
    }
}

/// Accept *dir* for this project, writing our marker into it: a folder that
/// belongs to another project, or already holds unmarked cargo output unless
/// it is this project's own default `target`, is refused.
fn prepare_target_dir(dir: &Path, root: &Path) -> Result<(), String> {
    let marker = dir.join(TARGET_MARKER);
    let existing = read_target_marker(&marker)?;
    if let Some(owner) = existing {
        if owner.is_empty() {
            return Err(format!(
                "build folder '{}' has an empty marker; use a fresh folder for this project",
                dir.display()
            ));
        }
        if !silk_sandbox::path::same(Path::new(&owner), root) {
            return Err(format!(
                "build folder '{}' belongs to another project ('{owner}'); use a separate build folder",
                dir.display()
            ));
        }
        return Ok(());
    }
    let default_target = root.join("target");
    if !silk_sandbox::path::same(dir, &default_target) && has_cargo_output(dir) {
        return Err(format!(
            "build folder '{}' already holds cargo output without Silk's marker; use an empty or fresh folder",
            dir.display()
        ));
    }
    fs::create_dir_all(dir).map_err(|e| format!("cannot create build folder '{}': {e}", dir.display()))?;
    match fs::OpenOptions::new().write(true).create_new(true).open(&marker) {
        Ok(mut file) => file
            .write_all(format!("{}\n", root.display()).as_bytes())
            .map_err(|e| format!("cannot write build folder marker '{}': {e}", marker.display())),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            let owner = read_target_marker(&marker)?.unwrap_or_default();
            if silk_sandbox::path::same(Path::new(&owner), root) {
                Ok(())
            } else {
                Err(format!(
                    "build folder '{}' belongs to another project ('{owner}'); use a separate build folder",
                    dir.display()
                ))
            }
        }
        Err(e) => Err(format!("cannot write build folder marker '{}': {e}", marker.display())),
    }
}

/// The argument list: skeleton, then each parameter the model gave.
pub fn build_argv(spec: &CommandSpec, args: &Args, sb: &Sandbox) -> Result<Vec<String>, String> {
    let mut argv: Vec<String> = spec.base_args.iter().map(|s| s.to_string()).collect();
    let mut target_dir: Option<PathBuf> = None;
    for param in &spec.params {
        let mut value = args.get(param.name).cloned().unwrap_or_else(|| param.default.clone());
        if param.required && (value.is_null() || value.as_str().is_some_and(|s| s.trim().is_empty())) {
            return Err(format!("'{}' is required and may not be empty", param.name));
        }
        if spec.toolchain_id == "git"
            && param.name == "remote"
            && value.as_str().is_some_and(|s| s.trim().is_empty())
        {
            value = param.default.clone();
        }
        if value.is_null()
            || (param.ty != ParamType::Bool && param.ty != ParamType::List && value == json!(""))
        {
            continue;
        }
        if param.ty == ParamType::Bool {
            if value.as_bool() == Some(true) {
                if let Some(f) = param.flag {
                    argv.push(f.into());
                }
            }
            continue;
        }
        if param.ty == ParamType::List {
            let items: Vec<&J> = match &value {
                J::Array(items) => items.iter().collect(),
                J::String(text) if text.is_empty() => continue,
                J::String(_) => vec![&value],
                _ => return Err(format!("'{}' must be a list of strings", param.name)),
            };
            for item in items {
                let text =
                    item.as_str().ok_or_else(|| format!("'{}' must be a list of strings", param.name))?;
                if text.is_empty() {
                    return Err(format!("'{}' contains an empty value", param.name));
                }
                check_value(spec.toolchain_id, param.name, text)?;
                let f = param.flag.ok_or_else(|| format!("'{}' has no flag", param.name))?;
                argv.push(format!("{f}={text}"));
            }
            continue;
        }
        let mut text = match &value {
            J::String(s) => s.clone(),
            other => other.to_string(),
        };
        if param.ty == ParamType::Path {
            let access = if param.name == "target_dir" { Access::Write } else { Access::Read };
            let resolved = sb.resolve(&text, access)?;
            if param.name == "target_dir" {
                target_dir = Some(resolved.path.clone());
            }
            text = resolved.path.to_string_lossy().into_owned();
        } else {
            check_value(spec.toolchain_id, param.name, &text)?;
            if spec.toolchain_id == "git" && param.name == "branch" {
                text = format!("refs/heads/{text}:refs/heads/{text}");
            }
        }
        if let Some(f) = param.flag {
            if param.ty == ParamType::Path {
                argv.push(format!("{f}={text}"));
            } else {
                argv.push(f.into());
                argv.push(text);
            }
        } else {
            argv.push(text);
        }
    }
    let package_given = match args.get("package") {
        Some(J::Array(items)) => !items.is_empty(),
        Some(J::String(text)) => !text.is_empty(),
        _ => false,
    };
    if args.get("workspace").and_then(J::as_bool) == Some(true) && package_given {
        return Err("'package' and 'workspace' cannot be used together; choose one.".into());
    }
    if let Some(dir) = target_dir {
        prepare_target_dir(&dir, sb.root())?;
    }
    Ok(argv)
}

/// Python's `_format_output`, capped in characters.
pub fn format_output(code: Option<i32>, stdout: &str, stderr: &str, limit: usize) -> String {
    let mut parts = vec![format!("exit code: {}", code.map_or("None".into(), |c| c.to_string()))];
    if !stdout.is_empty() {
        parts.push(format!("--- stdout ---\n{stdout}"));
    }
    if !stderr.is_empty() {
        parts.push(format!("--- stderr ---\n{stderr}"));
    }
    let text = parts.join("\n");
    if text.chars().count() > limit {
        format!("{}\n… (truncated at {limit} chars)", crate::util::chars(&text, limit))
    } else {
        text
    }
}

/// Resolves once the run is stopped with force (a soft stop lets a
/// running build finish).
pub(crate) async fn forced(control: RunControl) {
    loop {
        control.stopped().await;
        if control.stop_level() == StopLevel::Force {
            return;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

fn schema(spec: &CommandSpec) -> J {
    let mut props = Map::new();
    let mut required = Vec::new();
    for prm in &spec.params {
        let ty = match prm.ty {
            ParamType::Str | ParamType::Path => "string",
            ParamType::Int => "integer",
            ParamType::Bool => "boolean",
            ParamType::List => "array",
        };
        let mut v = json!({"type": ty, "description": prm.description});
        if prm.ty == ParamType::List {
            v["items"] = json!({"type": "string"});
        }
        if prm.required {
            required.push(prm.name);
        } else if !prm.default.is_null() {
            v["default"] = prm.default.clone();
        }
        props.insert(prm.name.into(), v);
    }
    json!({"type": "object", "properties": props, "required": required})
}

/// The commands the toolchains offer under the names their tools get: every
/// command its toolchain's rules leave on. A second toolchain of a kind gets
/// `_2`, `_3`, … after its tools' names.
fn named_specs<'a>(
    envs: &'a [ToolchainEnv],
    taken: &[String],
) -> Vec<(String, CommandSpec, &'a ToolchainEnv)> {
    let mut names: Vec<String> = taken.to_vec();
    let mut out = Vec::new();
    for env in envs {
        for mut spec in spec_pack(&env.id) {
            if spec.timeout_s == LONG_TIMEOUT_S {
                spec.timeout_s = f64::from(env.rules.time_limit_min) * 60.0;
            }
            let mut name = spec.tool_name.to_string();
            if names.contains(&name) {
                let mut i = 2;
                while names.contains(&format!("{name}_{i}")) {
                    i += 1;
                }
                name = format!("{name}_{i}");
            }
            // The name is taken by a command that is off too, so a second
            // toolchain's tool does not change its name with that switch.
            names.push(name.clone());
            if env.rules.allows(spec.tool_name) {
                out.push((name, spec, env));
            }
        }
    }
    out
}

/// The names of the tools [`toolchain_tools`] makes for *envs*, in order.
pub fn toolchain_tool_names(envs: &[ToolchainEnv]) -> Vec<String> {
    named_specs(envs, &[]).into_iter().map(|(name, _, _)| name).collect()
}

/// One tool per command the toolchains offer.
pub fn toolchain_tools(sb: Arc<Sandbox>, envs: &[ToolchainEnv], taken: &[String]) -> Vec<Arc<dyn Tool>> {
    named_specs(envs, taken)
        .into_iter()
        .map(|(name, spec, env)| {
            let limits = env.rules.limits(spec.tool_name);
            let space = if limits.is_empty() { "" } else { " " };
            let description = format!("{}{space}{limits} [{}]", spec.description, env.describe());
            let (rules, command) = (env.rules.clone(), spec.tool_name);
            let (sb, env, spec2) = (sb.clone(), env.clone(), spec.clone());
            let tool = FnTool::new(&name, &description, schema(&spec), move |a: Args, ctx| {
                let (sb, env, spec) = (sb.clone(), env.clone(), spec2.clone());
                async move {
                    // Checked again here, for a caller without a ToolBox.
                    env.rules.check(spec.tool_name, &a)?;
                    let argv = build_argv(&spec, &a, &sb)?;
                    let mut child =
                        ChildSpec::new(&env.executable, argv, sb.root()).with_policy(SpawnPolicy::FailClosed);
                    child.secrets = env.env.clone();
                    for (key, value) in &spec.env {
                        child.secrets.retain(|(name, _)| !name.eq_ignore_ascii_case(key));
                        child.secrets.push(((*key).to_string(), (*value).to_string()));
                    }
                    child.timeout = Duration::from_secs_f64(spec.timeout_s);
                    let _gate = if spec.writes_files {
                        Some(PathLocks::global().exclusive(sb.root()).await)
                    } else {
                        None
                    };
                    let out = process::run(&child, forced(ctx.control.clone())).await?;
                    if out.timed_out {
                        return Ok(format!(
                            "error: '{}' timed out after {:.0}s",
                            spec.tool_name, spec.timeout_s
                        ));
                    }
                    if out.cancelled {
                        return Ok(format!("error: '{}' was stopped", spec.tool_name));
                    }
                    Ok(format_output(out.code, &out.stdout, &out.stderr, spec.output_limit))
                }
            })
            .floor(spec.floor)
            .risk(spec.risk())
            .check(move |args| rules.check(command, args))
            .sequential()
            .timeout(Duration::from_secs_f64(spec.timeout_s + 10.0));
            let tool = if spec.always_ask { tool.always_ask() } else { tool };
            tool.arc()
        })
        .collect()
}
