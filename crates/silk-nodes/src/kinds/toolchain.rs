// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.toolchain` (§15.1 row 9): `ToolchainNode`, form **C**.
//!
//! A configured external toolchain — a Python interpreter or venv, ruff, mypy,
//! radon, maturin, cargo, the node linter — located on `PATH` (or named by an
//! absolute path), **version-probed**, and emitted on a `toolchains` wire the
//! ToolBox turns into tools. Nodes chain: `toolchains` → `toolchains` accumulates.
//!
//! ## Why it probes
//!
//! Python's words: *every enabled entry is version-probed on evaluation, so a
//! broken path fails here, visibly, instead of inside an agent run*. That is §9.4's
//! rule for a node that reaches outside the process — report the failure where a
//! person can act on it — and it is why a probe failure is a **status line**, not a
//! failed node: one misconfigured path must not take the graph down with it.
//!
//! A probe is `executable --version` (or the kind's own version arguments), bounded
//! by [`PROBE_TIMEOUT`]. [`run`] is the bound: `try_wait` polling, then `kill`. A
//! timer thread would leave the process behind, and a process this node started is
//! this node's to stop.
//!
//! ## What an entry is
//!
//! `toolchain_entries` holds what the table holds: `{kind, executable, enabled}`.
//! A `kind` the table does not know, an executable that is not there, and a probe
//! that exits non-zero are three different lines in the status, because they are
//! three different things to fix.
//!
//! The wire value of one probed toolchain is Python's `ToolchainEnv` minus its
//! `env` map (which no entry ever set): `{id, executable, version, label}`, and
//! `ports::validate("toolchains", …)` asks only that each entry name an
//! `executable`, which is the one fact a tool cannot be registered without.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use silk_sandbox::process::{SpawnPolicy, StdChild};

use crate::kernel::{NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::ports;
use crate::registry::KindEntry;

use super::parse_declaration;

/// The kind's declaration (`declarations/silk.toolchain.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.toolchain.json");

/// How long one probe gets, from Python's `probe_toolchain(timeout=10.0)`.
pub const PROBE_TIMEOUT: Duration = Duration::from_secs(10);

/// What `compute` says with nothing configured, Python's own sentence.
pub const NONE_CONFIGURED: &str = "No toolchains configured — Add one above.";

/// The executable names a known toolchain may be found under, and how to probe it.
///
/// Python's `KNOWN_TOOLCHAINS`, in its order: candidate names, then the version
/// arguments. `weave_lint` probes `--help` because the linter has no `--version`.
pub const KNOWN: &[(&str, &[&str], &[&str])] = &[
    ("python", &["python", "python3"], &["--version"]),
    ("ruff", &["ruff"], &["--version"]),
    ("weave_lint", &["weave-lint", "weave_lint"], &["--help"]),
    ("mypy", &["mypy"], &["--version"]),
    ("radon", &["radon"], &["--version"]),
    ("maturin", &["maturin"], &["--version"]),
    ("cargo", &["cargo"], &["--version"]),
    ("git", &["git"], &["--version"]),
];

/// Extensions Windows executes, in the order `PATHEXT` usually lists them.
pub const WINDOWS_EXTENSIONS: &[&str] = &["", ".exe", ".cmd", ".bat", ".com"];

/// `silk.toolchain`'s registry entry.
pub const ENTRY: KindEntry = KindEntry { id: "silk.toolchain", declaration: DECLARATION, make: new_kernel };

/// A new `silk.toolchain` kernel: what [`KindEntry::make`] hands a node.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(ToolchainKernel)
}

/// The settings a toolchain's pencil dialog saved, by kind.
pub const SETTINGS: &str = "toolchain_settings";

/// One probed toolchain: Python's `ToolchainEnv` without the unused `env` map.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Env {
    /// The kind's id: `python`, `cargo`, ….
    pub id: String,
    /// The absolute path that was probed.
    pub executable: String,
    /// The version line the probe printed.
    pub version: String,
    /// The label a person reads: `a (venv)`, or the id when there is no container.
    pub label: String,
}

impl Env {
    /// The wire value: the four keys a tool registration needs.
    pub fn value(&self) -> Value {
        json!({"id": self.id, "executable": self.executable, "version": self.version, "label": self.label})
    }

    /// `label (version)`, what the status line shows.
    pub fn describe(&self) -> String {
        let version = if self.version.is_empty() { "version unknown" } else { &self.version };
        format!("{}: {version}", self.label)
    }
}

/// Why a toolchain could not be probed: one sentence naming the fix.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolchainError(pub String);

impl std::fmt::Display for ToolchainError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// The names and version arguments of *kind*, if the table knows it.
pub fn spec(kind: &str) -> Option<(&'static [&'static str], &'static [&'static str])> {
    KNOWN.iter().find(|(known, _, _)| *known == kind).map(|(_, names, args)| (*names, *args))
}

/// Every kind the table knows, sorted, for an error message.
pub fn known_kinds() -> Vec<&'static str> {
    let mut kinds: Vec<&'static str> = KNOWN.iter().map(|(kind, _, _)| *kind).collect();
    kinds.sort_unstable();
    kinds
}

/// *name* as a path, searched for on *search_path* (`PATH` when `None`).
///
/// A name with a separator in it is a path and is only checked to exist; anything
/// else is looked for in each `PATH` entry, trying the extensions Windows
/// executes. The search path is a parameter rather than a read of the environment
/// so that the rule can be tested without editing a process-wide one.
pub fn locate(name: &str, search_path: Option<&str>) -> Option<PathBuf> {
    let name = name.trim();
    if name.is_empty() {
        return None;
    }
    let given = Path::new(name);
    if given.is_absolute() || name.contains('/') || name.contains('\\') {
        return given.is_file().then(|| given.to_path_buf());
    }
    let path = match search_path {
        Some(path) => path.to_string(),
        None => std::env::var("PATH").unwrap_or_default(),
    };
    let extensions: &[&str] = if cfg!(windows) { WINDOWS_EXTENSIONS } else { &[""] };
    for entry in std::env::split_paths(&path) {
        for extension in extensions {
            let candidate = entry.join(format!("{name}{extension}"));
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

/// The label a person reads for *id* at *executable*: Python's `_labelled`.
///
/// `…\<venv>\Scripts\python.exe` is `python (<venv>)` — the venv is the container
/// the interpreter sits in, and it is the one thing a path says about a toolchain
/// that its kind does not. Fewer than three components is no container.
pub fn label(id: &str, executable: &Path) -> String {
    let parts: Vec<&std::ffi::OsStr> = executable.components().map(|part| part.as_os_str()).collect();
    if parts.len() < 3 {
        return id.to_string();
    }
    let container = parts[parts.len() - 3].to_string_lossy().to_string();
    if container.is_empty() {
        id.to_string()
    } else {
        format!("{id} ({container})")
    }
}

/// The first non-blank line of *text*, trimmed.
fn first_line(text: &str) -> String {
    text.lines().map(str::trim).find(|line| !line.is_empty()).unwrap_or("").to_string()
}

/// Wait for *child* for at most *timeout*, killing it if it will not finish.
///
/// `try_wait` rather than `wait`: a `wait` with no bound is a node that hangs on a
/// wedged executable, and a bound enforced from another thread is a process left
/// running behind it. `kill` is the tree's, not the process's: the child came
/// from [`silk_sandbox::process`], so an interpreter that started a wedged
/// grandchild takes the grandchild with it.
pub fn wait_bounded(child: &mut StdChild, timeout: Duration) -> Result<(), ToolchainError> {
    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(_status)) => return Ok(()),
            Ok(None) if Instant::now() >= deadline => {
                let _ = child.start_kill();
                let _ = child.wait();
                return Err(ToolchainError(format!("did not answer within {}s", timeout.as_secs_f64())));
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(5)),
            Err(error) => return Err(ToolchainError(format!("could not be waited for: {error}"))),
        }
    }
}

/// Run `executable args…`, bounded, and hand back its two output streams.
///
/// A non-zero exit is an error naming the exit code and what it said, which is
/// §9.4's shape: the reason a person can act on, in the node's own words.
///
/// The probe is an agent-run command like any other, so it goes through
/// [`silk_sandbox::process`] under [`SpawnPolicy::FailClosed`]: a toolchain
/// executable that could not be put in its own process tree is not run at all.
/// Two consequences of that are worth knowing, because both are visible in a
/// node's status line (N12):
///
/// * **The environment is the scrubbed one.** [`silk_sandbox::process::scrubbed_env`]
///   hands the child the allow-list and nothing else, so `LD_LIBRARY_PATH`,
///   `DYLD_*`, `JAVA_HOME`, `CONDA_*`, `PYTHONHOME`, `PYENV_*` and `NODE_PATH`
///   do not reach it, and a credential-shaped name is dropped even when it is
///   allow-listed. That is deliberately the *same* environment a tool run gets:
///   `silk-tools` executes a toolchain from a `ChildSpec`, which is this same
///   scrub. So an interpreter that only works through one of those variables (a
///   conda environment without activation, a pyenv or asdf shim) fails its probe
///   and is shown as broken — which is what it would be when Silk ran it.
/// * **The bound is the whole job's.** `try_wait` is
///   [`silk_sandbox::process::StdChild`]'s, and `process_wrap`'s job object
///   reports a child as exited only once the *job* is empty, so a tool whose
///   `--version` leaves a background server behind is reported as "did not
///   answer within Ns" and that whole tree is killed by
///   [`wait_bounded`] (A5.4, E3).
pub fn run(executable: &Path, args: &[&str], timeout: Duration) -> Result<(String, String), ToolchainError> {
    let what = format!("'{}'", executable.display());
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let mut child = silk_sandbox::process::spawn_std_program(
        SpawnPolicy::FailClosed,
        executable,
        || {
            let mut command = std::process::Command::new(executable);
            // The same environment every other Silk child gets: the allow-list,
            // minus anything credential-shaped.
            command
                .args(args)
                .current_dir(&cwd)
                .env_clear()
                .envs(silk_sandbox::process::scrubbed_env(&[]))
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped());
            command
        },
        &what,
    )
    .map_err(|error| ToolchainError(format!("Probing '{}' failed: {error}", executable.display())))?;
    wait_bounded(&mut child, timeout)
        .map_err(|error| ToolchainError(format!("Probing '{}' {}", executable.display(), error.0)))?;
    let output = child
        .wait_with_output()
        .map_err(|error| ToolchainError(format!("Probing '{}' failed: {error}", executable.display())))?;
    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).to_string();
    if !output.status.success() {
        let said = first_line(if stderr.trim().is_empty() { &stdout } else { &stderr });
        let said: String = said.chars().take(200).collect();
        let code = output.status.code().map_or_else(|| "abnormally".to_string(), |code| code.to_string());
        return Err(ToolchainError(format!(
            "'{} {}' exited {code}: {said}",
            executable.display(),
            args.join(" ")
        )));
    }
    Ok((stdout, stderr))
}

/// Locate and version-probe one toolchain (Python's `probe_toolchain`).
pub fn probe(kind: &str, executable: &str, timeout: Duration) -> Result<Env, ToolchainError> {
    let (names, args) = spec(kind).ok_or_else(|| {
        ToolchainError(format!("Unknown toolchain '{kind}'. Known: {}", known_kinds().join(", ")))
    })?;
    let named = executable.trim();
    let located = if named.is_empty() {
        names.iter().find_map(|name| locate(name, None)).ok_or_else(|| {
            ToolchainError(format!("'{kind}' not found on PATH — set an explicit executable."))
        })?
    } else {
        locate(named, None).ok_or_else(|| ToolchainError(format!("Executable not found: {named}")))?
    };
    let (stdout, stderr) = run(&located, args, timeout)?;
    let version = {
        let line = first_line(&stdout);
        if line.is_empty() {
            first_line(&stderr)
        } else {
            line
        }
    };
    Ok(Env {
        id: kind.to_string(),
        executable: located.to_string_lossy().to_string(),
        version,
        label: label(kind, &located),
    })
}

/// One configured entry, as the table holds it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    /// Which toolchain it is.
    pub kind: String,
    /// The executable, or `""` to auto-locate on `PATH`.
    pub executable: String,
    /// Whether it is switched on; an entry is on unless it says otherwise.
    pub enabled: bool,
}

/// The entries a `toolchain_entries` value holds, in order (Python's filter).
///
/// An entry with no `kind` is not an entry — it was never configured, and probing
/// it would name a toolchain nobody chose.
pub fn entries(value: Option<&Value>) -> Vec<Entry> {
    let Some(items) = value.and_then(Value::as_array) else {
        return Vec::new();
    };
    items
        .iter()
        .filter_map(|item| {
            // The control is a tick list of kinds; older graphs saved maps.
            if let Some(kind) = item.as_str().map(str::trim).filter(|kind| !kind.is_empty()) {
                return Some(Entry { kind: kind.to_string(), executable: String::new(), enabled: true });
            }
            let map = item.as_object()?;
            let kind = map.get("kind").and_then(Value::as_str)?.trim().to_string();
            if kind.is_empty() {
                return None;
            }
            Some(Entry {
                kind,
                executable: map.get("executable").and_then(Value::as_str).unwrap_or("").to_string(),
                enabled: map.get("enabled").and_then(Value::as_bool).unwrap_or(true),
            })
        })
        .collect()
}

/// The entries a node probes: those of the list, and the program named for one
/// kind by the node's own `kind` and `executable` rows, ticked or not.
pub fn wanted(inputs: &PortValues) -> Vec<Entry> {
    let mut entries = entries(inputs.get("toolchain_entries"));
    let text = |name: &str| inputs.get(name).and_then(Value::as_str).unwrap_or("").trim().to_string();
    let (kind, executable) = (text("kind"), text("executable"));
    if kind.is_empty() || executable.is_empty() {
        return entries;
    }
    match entries.iter_mut().find(|entry| entry.kind == kind) {
        Some(entry) => entry.executable = executable,
        None => entries.push(Entry { kind, executable, enabled: true }),
    }
    entries
}

/// What one evaluation produced: the probed entries, and the lines to show.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Probed {
    /// The toolchains that answered, in entry order.
    pub environments: Vec<Env>,
    /// One line per entry: the version of a probe that worked, or the ⚠ reason.
    pub lines: Vec<String>,
}

/// Probe every enabled entry, in order.
pub fn probe_all(entries: &[Entry], timeout: Duration) -> Probed {
    let mut probed = Probed::default();
    for entry in entries.iter().filter(|entry| entry.enabled) {
        match probe(&entry.kind, &entry.executable, timeout) {
            Ok(environment) => {
                probed.lines.push(environment.describe());
                probed.environments.push(environment);
            }
            Err(error) => probed.lines.push(format!("⚠ {}: {error}", entry.kind)),
        }
    }
    probed
}

/// What agents may do with *env*, in one line.
pub fn allowed(env: &silk_tools::ToolchainEnv) -> String {
    let tools = silk_tools::toolchain_tool_names(std::slice::from_ref(env));
    if tools.is_empty() {
        return format!("{} for agents: nothing, every command is off", env.id);
    }
    let mut limits: Vec<String> = Vec::new();
    // The push states every limit there is, so the last one says it all.
    if let Some(limit) = tools.iter().rev().map(|tool| env.rules.limits(tool)).find(|text| !text.is_empty()) {
        limits.push(limit);
    }
    format!("{} for agents: {}. {}", env.id, tools.join(", "), limits.join(" ")).trim_end().to_string()
}

/// The status line: one line per entry, or the sentence for "nothing yet".
pub fn status(lines: &[String]) -> String {
    if lines.is_empty() {
        NONE_CONFIGURED.to_string()
    } else {
        lines.join("\n")
    }
}

/// The kernel.
#[derive(Debug, Default)]
pub struct ToolchainKernel;

impl SilkKernel for ToolchainKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        // Chaining: what arrived is carried on whatever happens below.
        let upstream = match inputs.get("toolchains") {
            None | Some(Value::Null) => Vec::new(),
            Some(value) => match ports::validate("toolchains", value) {
                Ok(()) => value.as_array().cloned().unwrap_or_default(),
                Err(error) => {
                    cx.display("status", json!(format!("Invalid toolchains: {}", error.message)));
                    return Ok(Outputs::new().with("toolchains", Value::Null));
                }
            },
        };

        let probed = probe_all(&wanted(inputs), PROBE_TIMEOUT);
        let mut toolchains = upstream;
        let mut lines = probed.lines;
        for environment in &probed.environments {
            let mut value = environment.value();
            if let Some(own) = inputs.get(SETTINGS).and_then(|all| all.get(&environment.id)) {
                value["settings"] = own.clone();
            }
            if let Some(env) = silk_tools::ToolchainEnv::from_value(&value) {
                lines.push(allowed(&env));
            }
            toolchains.push(value);
        }
        cx.display("status", json!(status(&lines)));
        Ok(Outputs::new().with("toolchains", Value::Array(toolchains)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sinks::RecordingSink;

    fn compute(inputs: PortValues) -> (Result<Outputs, NodeError>, String) {
        let mut sink = RecordingSink::new();
        let outcome = {
            let mut cx = SilkCx::detached("uid-toolchain", &mut sink);
            ToolchainKernel.compute(&inputs, &mut cx)
        };
        let status = sink.last_display("status").and_then(Value::as_str).unwrap_or("").to_string();
        (outcome, status)
    }

    /// A program that always exists, and the arguments that make it say something.
    fn shell() -> (&'static str, &'static [&'static str]) {
        if cfg!(windows) {
            ("cmd", &["/C"])
        } else {
            ("sh", &["-c"])
        }
    }

    /// Run one shell word, as a probe would.
    fn shell_run(word: &str, timeout: Duration) -> Result<(String, String), ToolchainError> {
        let (program, prefix) = shell();
        let mut args: Vec<&str> = prefix.to_vec();
        args.push(word);
        let located = locate(program, None).expect("a shell on this machine");
        run(&located, &args, timeout)
    }

    #[test]
    fn the_ticked_kinds_are_probed_and_one_may_have_its_own_program() {
        let at = |kind: &str, path: &str| Entry { kind: kind.into(), executable: path.into(), enabled: true };
        let ticked = PortValues::new().with("toolchain_entries", json!(["ruff", "python"]));
        assert_eq!(wanted(&ticked), [at("ruff", ""), at("python", "")]);
        let own = ticked.with("kind", json!("python")).with("executable", json!(" C:/py.exe "));
        assert_eq!(wanted(&own), [at("ruff", ""), at("python", "C:/py.exe")]);
        let unticked =
            PortValues::new().with("kind", json!("cargo")).with("executable", json!("C:/cargo.exe"));
        assert_eq!(wanted(&unticked), [at("cargo", "C:/cargo.exe")], "a named program is wanted");
        assert!(wanted(&PortValues::new().with("kind", json!("cargo"))).is_empty());
    }

    /// E3: a probe is a scrubbed child now, so a credential-shaped variable in
    /// Silk's own environment does not reach the toolchain it starts, and
    /// neither does anything the allow-list drops (`LD_LIBRARY_PATH`,
    /// `JAVA_HOME`, … — the variables that make a probe disagree with how the
    /// tool is later run). The environment is handed to the scrubber rather than
    /// made global: `set_var` in this multi-threaded test binary would race the
    /// other tests' reads of the environment, which is undefined behaviour on
    /// glibc (N18).
    #[test]
    fn a_probe_does_not_inherit_a_secret() {
        let ambient = [
            ("SILK_TOOLCHAIN_TEST_TOKEN".to_string(), "leak-me".to_string()),
            ("PATH".to_string(), "/usr/bin".to_string()),
            ("LD_LIBRARY_PATH".to_string(), "/opt/lib".to_string()),
            ("JAVA_HOME".to_string(), "/opt/jdk".to_string()),
            ("CONDA_PREFIX".to_string(), "/opt/conda".to_string()),
        ];
        let child = silk_sandbox::process::scrubbed_env_from(ambient, &[]);
        let names: Vec<&str> = child.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(names, ["PATH"], "only the allow-list reaches the probe, never a secret: {child:?}");
        let kept = child.iter().find(|(name, _)| name == "PATH").map(|(_, value)| value.as_str());
        assert_eq!(kept, Some("/usr/bin"), "the allow-listed value is the one handed over");
    }

    #[test]
    fn nothing_configured_says_so_and_hands_the_chain_on() {
        let (outcome, status) = compute(PortValues::new());
        assert_eq!(outcome.expect("nothing to probe").get("toolchains"), Some(&json!([])));
        assert_eq!(status, NONE_CONFIGURED);
    }

    #[test]
    fn the_table_is_pythons_known_toolchains() {
        assert_eq!(
            known_kinds(),
            ["cargo", "git", "maturin", "mypy", "python", "radon", "ruff", "weave_lint"]
        );
        assert_eq!(spec("python"), Some((&["python", "python3"][..], &["--version"][..])));
        assert_eq!(spec("weave_lint"), Some((&["weave-lint", "weave_lint"][..], &["--help"][..])));
        assert_eq!(spec("git"), Some((&["git"][..], &["--version"][..])));
        assert_eq!(spec("nonsense"), None);
    }

    #[test]
    fn an_entry_is_only_an_entry_when_it_names_a_kind() {
        let parsed = entries(Some(&json!([
            {"kind": "python", "executable": "C:/py.exe"},
            {"kind": "", "executable": "C:/x.exe"},
            {"executable": "C:/y.exe"},
            {"kind": "ruff", "enabled": false},
            {"kind": "cargo", "enabled": true},
            7,
        ])));
        assert_eq!(
            parsed,
            vec![
                Entry { kind: "python".into(), executable: "C:/py.exe".into(), enabled: true },
                Entry { kind: "ruff".into(), executable: String::new(), enabled: false },
                Entry { kind: "cargo".into(), executable: String::new(), enabled: true },
            ]
        );
        assert!(entries(None).is_empty());
        assert!(entries(Some(&json!("nonsense"))).is_empty());
    }

    #[test]
    fn a_disabled_entry_is_not_probed_at_all() {
        let probed = probe_all(
            &[Entry { kind: "nonsense".into(), executable: String::new(), enabled: false }],
            Duration::from_millis(50),
        );
        assert!(probed.environments.is_empty());
        assert!(probed.lines.is_empty(), "a switched-off entry says nothing");
        assert_eq!(status(&probed.lines), NONE_CONFIGURED);
    }

    #[test]
    fn a_kind_the_table_does_not_know_names_the_ones_it_does() {
        let probed = probe_all(
            &[Entry { kind: "carrier-pigeon".into(), executable: String::new(), enabled: true }],
            Duration::from_millis(50),
        );
        assert!(probed.environments.is_empty());
        assert_eq!(
            probed.lines,
            ["⚠ carrier-pigeon: Unknown toolchain 'carrier-pigeon'. Known: cargo, git, maturin, mypy, \
                 python, radon, ruff, weave_lint"]
        );
    }

    #[test]
    fn an_executable_that_is_not_there_is_named_as_it_was_typed() {
        let probed = probe_all(
            &[Entry { kind: "python".into(), executable: "C:/no/such/python.exe".into(), enabled: true }],
            Duration::from_millis(50),
        );
        assert_eq!(probed.lines, ["⚠ python: Executable not found: C:/no/such/python.exe"]);
    }

    #[test]
    fn a_toolchain_that_is_present_is_probed_and_labelled() {
        // The cargo running these tests is on this machine by definition, so the
        // one real probe here needs nothing installed.
        let env = probe("cargo", env!("CARGO"), PROBE_TIMEOUT).expect("the cargo running this test");
        assert_eq!(env.id, "cargo");
        assert!(env.version.to_lowercase().starts_with("cargo"), "{}", env.version);
        assert!(env.label.starts_with("cargo ("), "{}", env.label);
        assert_eq!(env.describe(), format!("{}: {}", env.label, env.version));
        ports::validate("toolchains", &json!([env.value()])).expect("a toolchains list");
    }

    #[test]
    fn a_probe_that_exits_non_zero_names_the_code_and_what_it_said() {
        let word = if cfg!(windows) { "echo boom 1>&2 & exit 7" } else { "echo boom 1>&2; exit 7" };
        let error = shell_run(word, Duration::from_secs(10)).expect_err("a failing probe");
        assert!(error.0.contains("exited 7"), "{error}");
        assert!(error.0.contains("boom"), "{error}");
    }

    #[test]
    fn a_probe_that_hangs_is_killed_and_bounded() {
        // A wedged executable must not hold an evaluation: the wait is bounded and
        // the process this node started is stopped, not abandoned.
        let word = if cfg!(windows) { "ping -n 6 127.0.0.1 >nul" } else { "sleep 5" };
        let started = Instant::now();
        let error = shell_run(word, Duration::from_millis(20)).expect_err("a wedged probe");
        assert!(error.0.contains("did not answer within 0.02s"), "{error}");
        assert!(started.elapsed() < Duration::from_secs(4), "the bound held");
    }

    #[test]
    fn a_label_is_the_container_the_executable_sits_in() {
        assert_eq!(label("python", Path::new("C:/venvs/a/Scripts/python.exe")), "python (a)");
        assert_eq!(label("ruff", Path::new("/home/me/.local/bin/ruff")), "ruff (.local)");
        // Fewer than three components is no container at all.
        assert_eq!(label("cargo", Path::new("cargo")), "cargo");
        assert_eq!(label("cargo", Path::new("./cargo")), "cargo");
    }

    #[test]
    fn the_search_path_is_a_parameter_so_the_rule_can_be_tested() {
        // A path with a separator is only checked to exist.
        assert!(locate(env!("CARGO"), Some("")).is_some(), "{}", env!("CARGO"));
        assert!(locate("C:/no/such/thing", Some("")).is_none());
        // A bare name is looked for in the entries given, nowhere else.
        assert!(locate("cargo", Some("C:/no/such/folder")).is_none());
        assert!(locate("", Some("C:/no/such/folder")).is_none());
        // The folder this test binary sits in holds something findable by name.
        let me = std::env::current_exe().expect("the test binary");
        let dir = me.parent().expect("a folder");
        let name = me.file_name().expect("a name").to_string_lossy().to_string();
        let stem = name.split('.').next().unwrap_or(&name).to_string();
        assert!(locate(&stem, Some(&dir.to_string_lossy())).is_some(), "{stem} in {}", dir.display());
    }

    #[test]
    fn an_invalid_chain_is_reported_rather_than_raised() {
        let (outcome, status) = compute(PortValues::new().with("toolchains", json!("nonsense")));
        let outputs = outcome.expect("a refused chain is not a failed node");
        assert!(outputs.get("toolchains").expect("toolchains").is_null());
        assert!(status.starts_with("Invalid toolchains: needs a list of toolchain specs"), "{status}");
    }

    #[test]
    fn a_chain_is_carried_and_the_probed_entries_follow_it() {
        let upstream = json!([{"id": "cargo", "executable": "C:/bin/cargo.exe", "label": "cargo"}]);
        let (outcome, status) = compute(
            PortValues::new()
                .with("toolchains", upstream.clone())
                .with("toolchain_entries", json!([{"kind": "cargo", "executable": env!("CARGO")}])),
        );
        let toolchains = outcome.expect("a chain").get("toolchains").cloned().expect("toolchains");
        let toolchains = toolchains.as_array().expect("a list");
        assert_eq!(toolchains.len(), 2);
        assert_eq!(toolchains[0], upstream[0]);
        assert_eq!(toolchains[1]["id"], "cargo");
        assert!(toolchains[1]["version"].as_str().expect("a version").to_lowercase().starts_with("cargo"));
        assert!(status.starts_with("cargo ("), "{status}");
    }

    /// The pencil dialogs switch the commands there are, with the defaults the
    /// rules have: a dialog that says "main is protected" has to be right.
    #[test]
    fn the_dialogs_offer_the_commands_and_their_defaults() {
        let declaration = ToolchainKernel::declaration();
        let controls = declaration["controls"].as_array().expect("controls");
        let tree = controls.iter().find(|control| control["name"] == "toolchain_entries").expect("the list");
        assert_eq!(tree["settings_in"], SETTINGS);
        assert!(controls.iter().any(|control| control["name"] == SETTINGS));
        let options = tree["options"].as_array().expect("options");
        let ids: Vec<&str> = options.iter().filter_map(|option| option["value"].as_str()).collect();
        assert_eq!(ids, silk_tools::toolchain::PACKS);
        for option in options {
            let id = option["value"].as_str().expect("an id");
            let settings = option["settings"].as_array().expect("settings");
            let switches: Vec<&str> = settings
                .iter()
                .filter(|setting| setting["kind"] == "bool")
                .filter_map(|setting| setting["name"].as_str())
                .collect();
            let commands: Vec<&str> =
                silk_tools::toolchain::spec_pack(id).iter().map(|spec| spec.tool_name).collect();
            assert_eq!(switches, commands, "{id}");
            let defaults: serde_json::Map<String, Value> = settings
                .iter()
                .map(|setting| (setting["name"].as_str().expect("a name").into(), setting["default"].clone()))
                .collect();
            assert_eq!(
                silk_tools::ToolchainRules::from_settings(&Value::Object(defaults)),
                silk_tools::ToolchainRules::default(),
                "{id}"
            );
        }
    }

    #[test]
    fn the_pencils_settings_travel_with_the_toolchain() {
        let (outcome, status) = compute(
            PortValues::new()
                .with("toolchain_entries", json!([{"kind": "cargo", "executable": env!("CARGO")}]))
                .with(SETTINGS, json!({"cargo": {"cargo_build": false}, "git": {"git_push": false}})),
        );
        let toolchains = outcome.expect("a toolchain").get("toolchains").cloned().expect("toolchains");
        assert_eq!(toolchains[0]["settings"], json!({"cargo_build": false}), "its own, not git's");
        assert!(
            status.contains("cargo for agents: cargo_check, cargo_test, cargo_clippy, cargo_fmt."),
            "{status}"
        );
    }

    #[test]
    fn the_declaration_is_the_one_the_registry_publishes() {
        let declaration = ToolchainKernel::declaration();
        assert_eq!(declaration["kind"], "silk.toolchain");
        assert!(
            declaration["meta"].get("supersedes").is_none(),
            "ToolchainNode: a v7 declaration aliases no V6 class"
        );
        assert_eq!(declaration["state"]["api"], 2);
    }
}
