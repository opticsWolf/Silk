// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The node-dev loop (§9.7, D69–D80): an agent declares a compute node,
//! writes it in Rust, builds it as a WASM component, proves it, hot-loads
//! it into Weave's `scratch_wasm` set, benches it and asks for promotion.
//! The ten `node_dev_*` tools drive the `weave-dev` CLI.
//!
//! The workspace is `<project>/.silk/dev/`:
//!
//! * `kinds/<Kind>/spec.json` and `state.json`: the declaration and where
//!   the kind stands (built, proven and benched, each against a SHA-256);
//! * `src/<snake>/`: the kind's crate, scaffolded by `weave-dev scaffold`;
//! * `scratch_wasm/`: one plugin set, a component per built kind. Weave
//!   marks that set's kinds unreviewed (rule 4).
//!
//! WASM only: an agent-written node runs sandboxed until a person
//! promotes it, and promotion to a native library is the person's own act
//! in the Grant Manager, never a tool. The examples in the declaration
//! are the oracle (`weave-dev conform`); Python's separate reference
//! function has no Rust twin.
//!
//! Floors: `declare`, `scaffold`, `write_kernel` Mutating; `reference`,
//! `status` ReadOnly; `build`, `prove`, `bench` Process; `load`,
//! `promote` Load (always asked, D77).

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use serde_json::{json, Value as J};
use silk_core::{Floor, FnTool, RunControl, Tool};
use silk_sandbox::pins::digest_file;
use silk_sandbox::process::{self, ChildSpec, SpawnPolicy};
use silk_sandbox::{PathLocks, PinStore};

use crate::graph::GraphSlot;
use crate::toolchain::forced;
use crate::util::{self, object, string, Args};
use crate::weave::WeaveControlClient;

pub const OP_DECLARE: &str = "node_dev_declare";
pub const OP_REFERENCE: &str = "node_dev_reference";
pub const OP_SCAFFOLD: &str = "node_dev_scaffold";
pub const OP_WRITE_KERNEL: &str = "node_dev_write_kernel";
pub const OP_BUILD: &str = "node_dev_build";
pub const OP_PROVE: &str = "node_dev_prove";
pub const OP_LOAD: &str = "node_dev_load";
pub const OP_BENCH: &str = "node_dev_bench";
pub const OP_PROMOTE: &str = "node_dev_promote";
pub const OP_STATUS: &str = "node_dev_status";

/// Weave's set id for agent-written WASM (`weave_plugin::is_scratch`).
pub const SCRATCH_SET: &str = "scratch_wasm";

const PORT_TYPES: [&str; 6] = ["float", "int", "bool", "string", "ndarray", "json"];
const PARAM_TYPES: [&str; 4] = ["float", "int", "bool", "string"];

/// Where node-dev works and what it runs.
#[derive(Clone)]
pub struct NodeDevEnv {
    /// The `weave-dev` executable.
    pub weave_dev: PathBuf,
    /// The `weave-node` SDK the crates build against.
    pub sdk: PathBuf,
    /// `<project>/.silk/dev`.
    pub workspace: PathBuf,
    /// Where a promoted set goes (a plugin root Weave loads).
    pub promote_root: PathBuf,
    /// Silk's record of what a person approved.
    pub pins: PinStore,
    /// A shared cargo target directory (default `<workspace>/target`).
    pub target_dir: Option<PathBuf>,
    /// One `weave-dev build` at most this long.
    pub build_timeout: Duration,
}

impl NodeDevEnv {
    pub fn new(
        weave_dev: PathBuf,
        sdk: PathBuf,
        project: &Path,
        promote_root: PathBuf,
        pins: PinStore,
    ) -> Self {
        NodeDevEnv {
            weave_dev,
            sdk,
            workspace: project.join(".silk").join("dev"),
            promote_root,
            pins,
            target_dir: None,
            build_timeout: Duration::from_secs(3600),
        }
    }

    pub fn scratch(&self) -> PathBuf {
        self.workspace.join(SCRATCH_SET)
    }
    fn kind_dir(&self, kind: &str) -> PathBuf {
        self.workspace.join("kinds").join(kind)
    }
    fn crate_dir(&self, kind: &str) -> PathBuf {
        self.workspace.join("src").join(snake(kind))
    }
    fn target(&self) -> PathBuf {
        self.target_dir.clone().unwrap_or_else(|| self.workspace.join("target"))
    }
    fn wasm(&self, kind: &str) -> PathBuf {
        self.scratch().join("bin").join(format!("{}.wasm", snake(kind)))
    }
    fn component(&self, kind: &str) -> String {
        format!("{SCRATCH_SET}.{}", snake(kind))
    }

    fn read(&self, kind: &str, file: &str) -> Result<J, String> {
        let p = self.kind_dir(kind).join(file);
        let text = std::fs::read_to_string(&p)
            .map_err(|_| format!("'{kind}' is not declared. Call {OP_DECLARE} first."))?;
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", p.display()))
    }
    fn spec(&self, kind: &str) -> Result<J, String> {
        check_ident(kind, "kind")?;
        self.read(kind, "spec.json")
    }
    fn state(&self, kind: &str) -> J {
        self.read(kind, "state.json").unwrap_or_else(|_| json!({}))
    }
    fn save_state(&self, kind: &str, state: &J) -> Result<(), String> {
        write(
            &self.kind_dir(kind).join("state.json"),
            &serde_json::to_string_pretty(state).unwrap_or_default(),
        )
    }
    /// The declared kinds, sorted.
    pub fn kinds(&self) -> Vec<String> {
        let mut out: Vec<String> = std::fs::read_dir(self.workspace.join("kinds"))
            .into_iter()
            .flatten()
            .flatten()
            .filter(|e| e.path().join("spec.json").is_file())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        out.sort();
        out
    }
}

fn write(path: &Path, text: &str) -> Result<(), String> {
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
    }
    std::fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))
}

/// `SumSquares` -> `sum_squares`.
pub fn snake(kind: &str) -> String {
    let mut out = String::new();
    for (i, c) in kind.chars().enumerate() {
        if c.is_uppercase() && i > 0 {
            out.push('_');
        }
        out.extend(c.to_lowercase());
    }
    out
}

fn check_ident(name: &str, what: &str) -> Result<(), String> {
    let ok = name.chars().next().is_some_and(|c| c.is_ascii_alphabetic())
        && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
    if ok {
        Ok(())
    } else {
        Err(format!("'{name}' is not a valid {what}: letters, digits and '_', starting with a letter."))
    }
}

/// What is wrong with a declaration, every problem at once.
pub fn lint_spec(spec: &J) -> Vec<String> {
    let mut errs = vec![];
    let kind = spec["kind"].as_str().unwrap_or_default();
    if let Err(e) = check_ident(kind, "kind") {
        errs.push(e);
    } else if !kind.starts_with(|c: char| c.is_ascii_uppercase()) {
        errs.push(format!("kind '{kind}' must be CamelCase."));
    }
    if spec["description"].as_str().unwrap_or_default().trim().is_empty() {
        errs.push("description is empty: say what the node computes.".into());
    }
    let mut names: Vec<String> = vec![];
    for (side, types) in
        [("inputs", &PORT_TYPES[..]), ("outputs", &PORT_TYPES[..]), ("params", &PARAM_TYPES[..])]
    {
        for p in spec[side].as_array().into_iter().flatten() {
            let name = p["name"].as_str().unwrap_or_default();
            if let Err(e) = check_ident(name, &format!("{side} name")) {
                errs.push(e);
            } else if name.chars().any(|c| c.is_ascii_uppercase()) {
                errs.push(format!("{side} name '{name}' must be snake_case."));
            }
            if names.iter().any(|n| n == name) {
                errs.push(format!("'{name}' is declared twice."));
            }
            names.push(name.into());
            let dt = p["datatype"].as_str().unwrap_or(if side == "params" { "float" } else { "" });
            if !types.contains(&dt) {
                errs.push(format!("{side} '{name}' has datatype '{dt}'; use one of {}.", types.join(", ")));
            }
            if side == "params" && p.get("default").is_none_or(J::is_null) {
                errs.push(format!("param '{name}' needs a default."));
            }
        }
    }
    if spec["outputs"].as_array().is_none_or(|o| o.is_empty()) {
        errs.push("declare at least one output.".into());
    }
    let examples = spec["examples"].as_array().cloned().unwrap_or_default();
    if examples.is_empty() {
        errs.push("give at least one example with expected outputs: they are the conformance cases.".into());
    }
    let declared = |side: &str| -> Vec<String> {
        spec[side]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|p| p["name"].as_str().map(String::from))
            .collect()
    };
    for (i, ex) in examples.iter().enumerate() {
        if ex["outputs"].as_object().is_none_or(|o| o.is_empty()) {
            errs.push(format!("examples[{i}] has no expected outputs."));
        }
        for side in ["inputs", "params", "outputs"] {
            let have = declared(side);
            for k in ex[side].as_object().into_iter().flatten().map(|(k, _)| k) {
                if !have.contains(k) {
                    errs.push(format!("examples[{i}].{side} names '{k}', which is not declared."));
                }
            }
        }
    }
    errs
}

fn rust_type(dt: &str) -> &'static str {
    match dt {
        "int" => "i64",
        "bool" => "bool",
        "string" => "String",
        "ndarray" => "Vec<f64>",
        "json" => "Json",
        _ => "f64",
    }
}

fn rust_literal(dt: &str, v: &J) -> String {
    match dt {
        "string" => J::String(v.as_str().map(String::from).unwrap_or_else(|| v.to_string())).to_string(),
        "bool" => v.as_bool().unwrap_or(false).to_string(),
        "int" => v.as_i64().unwrap_or_else(|| v.as_f64().unwrap_or(0.0) as i64).to_string(),
        _ => format!("{:?}", v.as_f64().unwrap_or(0.0)),
    }
}

fn attr_text(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

/// The crate's `src/lib.rs` for a declaration, `compute` left to write.
pub fn render_lib(spec: &J) -> String {
    let kind = spec["kind"].as_str().unwrap_or_default();
    let desc = spec["description"].as_str().unwrap_or_default().trim();
    let class = spec["category"].as_str().filter(|c| !c.is_empty()).unwrap_or("Generated");
    let mut s = format!(
        "//! `{kind}`: {desc}\n//!\n//! Written by node-dev from its declaration. Keep the struct, its\n//! attributes and the export; fill in `compute`.\n\nuse weave_node::prelude::*;\n\n/// {desc}\n#[derive(Default, Node)]\n#[node(\n    kind = \"{kind}\",\n    class = \"{}\",\n    state_api = 1",
        attr_text(class)
    );
    for ex in spec["examples"].as_array().into_iter().flatten() {
        let ex = json!({"inputs": ex.get("inputs").cloned().unwrap_or(json!({})),
                        "params": ex.get("params").cloned().unwrap_or(json!({})),
                        "outputs": ex["outputs"]});
        s += &format!(",\n    example = r#\"{ex}\"#");
    }
    s += &format!("\n)]\npub struct {kind} {{\n");
    for (side, attr) in [("inputs", "input"), ("params", "param"), ("outputs", "output")] {
        for p in spec[side].as_array().into_iter().flatten() {
            let name = p["name"].as_str().unwrap_or_default();
            let dt = p["datatype"].as_str().unwrap_or("float");
            let d = attr_text(p["description"].as_str().unwrap_or_default());
            let mut args = vec![];
            if attr == "param" {
                args.push(format!("default = {}", rust_literal(dt, &p["default"])));
                for (k, key) in [("minimum", "min"), ("maximum", "max")] {
                    if let (Some(v), true) = (p[k].as_f64(), dt == "float" || dt == "int") {
                        args.push(format!("{key} = {}", rust_literal(dt, &json!(v))));
                    }
                }
                if !d.is_empty() {
                    args.push(format!("label = \"{d}\""));
                }
            } else if !d.is_empty() {
                args.push(format!("description = \"{d}\""));
            }
            let a = if args.is_empty() { String::new() } else { format!("({})", args.join(", ")) };
            s += &format!("    #[{attr}{a}]\n    {name}: {},\n", rust_type(dt));
        }
    }
    s += &format!(
        "}}\n\nimpl Compute for {kind} {{\n    fn compute(&mut self, _ctx: &mut Ctx) -> Result<(), String> {{\n        Err(\"not written yet\".into())\n    }}\n}}\n\nweave_node::export!({kind});\n"
    );
    s
}

/// The `scratch_wasm` manifest: a component per kind with a build.
fn scratch_manifest(env: &NodeDevEnv) -> String {
    let mut s = format!(
        "format = \"weave-plugin 1.1\"\n\n[plugin]\npublisher = \"local\"\nid = \"{SCRATCH_SET}\"\nversion = \"0.1.0\"\nweave = \">=0.1, <0.2\"\nname = \"Silk node-dev (unreviewed)\"\n"
    );
    for kind in env.kinds() {
        if env.wasm(&kind).is_file() {
            s += &format!(
                "\n[[component]]\nid = \"{}\"\nprovider = \"wasm\"\npath = \"bin/{}.wasm\"\ncontract = \"weave-node 2.0\"\nnodes = [\"{kind}\"]\n",
                env.component(&kind),
                snake(&kind)
            );
        }
    }
    s
}

/// Run `weave-dev` scrubbed, stopping on a forced stop.
async fn weave_dev(
    env: &NodeDevEnv,
    args: Vec<String>,
    control: &RunControl,
    timeout: Duration,
) -> Result<process::ChildOutput, String> {
    // An agent asked for this command (A5.4): if the platform cannot put it in
    // its own tree, it does not run at all, rather than run unguarded.
    let mut child = ChildSpec::new(&env.weave_dev, args, &env.workspace).with_policy(SpawnPolicy::FailClosed);
    child.timeout = timeout;
    std::fs::create_dir_all(&env.workspace).map_err(|e| e.to_string())?;
    let out = process::run(&child, forced(control.clone())).await?;
    if out.timed_out {
        return Err(format!("weave-dev timed out after {}s", timeout.as_secs()));
    }
    if out.cancelled {
        return Err("weave-dev was stopped".into());
    }
    Ok(out)
}

fn findings(stdout: &str) -> Vec<J> {
    stdout
        .lines()
        .filter_map(|l| serde_json::from_str::<J>(l.trim()).ok())
        .flat_map(|v| v["findings"].as_array().cloned().unwrap_or_default())
        .collect()
}

fn errors_of(f: &[J]) -> Vec<J> {
    f.iter().filter(|x| x["severity"] == "error").cloned().collect()
}

/// The compiler's error lines, for the model to fix.
fn compile_errors(stderr: &str) -> Vec<String> {
    let lines: Vec<&str> = stderr.lines().collect();
    let mut out = vec![];
    for (i, l) in lines.iter().enumerate() {
        if l.starts_with("error") {
            let next = lines.get(i + 1).map(|n| n.trim()).unwrap_or("");
            let at = if next.starts_with("-->") {
                next.to_string()
            } else if next.is_empty() {
                // Cargo's own errors explain themselves after "Caused by:".
                lines[i + 1..].iter().take(6).map(|x| x.trim()).collect::<Vec<_>>().join(" ")
            } else {
                String::new()
            };
            out.push(format!("{l} {at}").trim().to_string());
        }
    }
    if out.is_empty() {
        out.push(util::chars(stderr.trim(), 2000));
    }
    out
}

type Res = Result<J, String>;

fn declare(env: &NodeDevEnv, a: &Args) -> Res {
    let mut spec = J::Object(a.clone());
    for (k, d) in [
        ("inputs", json!([])),
        ("params", json!([])),
        ("budget_ms", json!(0.0)),
        ("category", json!("Generated")),
    ] {
        if spec.get(k).is_none_or(J::is_null) {
            spec[k] = d;
        }
    }
    let errs = lint_spec(&spec);
    if !errs.is_empty() {
        return Err(format!("The declaration does not lint clean: {}", errs.join(" ")));
    }
    let kind = spec["kind"].as_str().unwrap_or_default().to_string();
    write(&env.kind_dir(&kind).join("spec.json"), &serde_json::to_string_pretty(&spec).unwrap_or_default())?;
    env.save_state(&kind, &json!({"declared": true}))?;
    Ok(json!({"kind": kind, "next": OP_SCAFFOLD}))
}

const GUIDE: &str = "A node is a Rust struct with #[derive(Default, Node)] and #[node(kind = \"...\", class = \"...\", state_api = 1, example = r#\"{...}\"#)] (example repeats; each is a conformance case). Fields: #[input(description = \"...\")], #[param(default = ..., min = ..., max = ..., label = \"...\")], #[output(description = \"...\")]. Types: f64 float, i64 int, bool, String string, Vec<f64> ndarray, Json json. Then impl Compute { fn compute(&mut self, _ctx: &mut Ctx) -> Result<(), String> } reads the inputs and params from self and sets the outputs on self; Err(text) is the node's error. End with weave_node::export!(Kind). It builds as a WASM component: no threads, no files, no network, no environment.";

fn reference(env: &NodeDevEnv, a: &Args) -> Res {
    let kind = util::s(a, "kind", "");
    let mut out = json!({"guide": GUIDE, "sdk": env.sdk});
    if !kind.is_empty() {
        let spec = env.spec(&kind)?;
        let lib = env.crate_dir(&kind).join("src/lib.rs");
        out["spec"] = spec.clone();
        out["lib_rs"] = json!(std::fs::read_to_string(&lib).unwrap_or_else(|_| render_lib(&spec)));
    }
    Ok(out)
}

async fn scaffold(env: &NodeDevEnv, a: &Args, control: &RunControl) -> Res {
    let kind = util::s(a, "kind", "");
    let spec = env.spec(&kind)?;
    let dir = env.crate_dir(&kind);
    if !dir.join("Cargo.toml").is_file() {
        let args = vec![
            "scaffold".into(),
            "rust".into(),
            dir.to_string_lossy().into_owned(),
            "--kind".into(),
            kind.clone(),
            "--sdk".into(),
            // Cargo rejects a verbatim `\\?\` path in a dependency.
            env.sdk.to_string_lossy().trim_start_matches(r"\\?\").replace('\\', "/"),
        ];
        let out = weave_dev(env, args, control, Duration::from_secs(120)).await?;
        if out.code != Some(0) {
            return Err(format!("weave-dev scaffold failed: {}", util::chars(out.stderr.trim(), 2000)));
        }
    }
    let lib = render_lib(&spec);
    write(&dir.join("src/lib.rs"), &lib)?;
    env.save_state(&kind, &json!({"declared": true, "scaffolded": true}))?;
    Ok(json!({"kind": kind, "crate": dir, "lib_rs": lib, "next": OP_WRITE_KERNEL}))
}

fn write_kernel(env: &NodeDevEnv, a: &Args) -> Res {
    let kind = util::s(a, "kind", "");
    env.spec(&kind)?;
    let dir = env.crate_dir(&kind);
    if !dir.join("Cargo.toml").is_file() {
        return Err(format!("Scaffold '{kind}' first ({OP_SCAFFOLD})."));
    }
    let source = util::s(a, "source", "");
    if !source.contains(&format!("export!({kind})")) {
        return Err(format!(
            "The source must end with weave_node::export!({kind}); keep the scaffold's struct and export."
        ));
    }
    write(&dir.join("src/lib.rs"), &source)?;
    env.save_state(&kind, &json!({"declared": true, "scaffolded": true, "written": true}))?;
    Ok(json!({"kind": kind, "bytes": source.len(), "next": OP_BUILD}))
}

async fn build(env: &NodeDevEnv, a: &Args, control: &RunControl) -> Res {
    let kind = util::s(a, "kind", "");
    env.spec(&kind)?;
    let dir = env.crate_dir(&kind);
    if !dir.join("Cargo.toml").is_file() {
        return Err(format!("Scaffold '{kind}' first ({OP_SCAFFOLD})."));
    }
    let _gate = PathLocks::global().exclusive(&env.workspace).await;
    let args = vec![
        "build".into(),
        dir.to_string_lossy().into_owned(),
        "--target".into(),
        "wasm".into(),
        "--release".into(),
        "--target-dir".into(),
        env.target().to_string_lossy().into_owned(),
    ];
    let out = weave_dev(env, args, control, env.build_timeout).await?;
    if out.code != Some(0) {
        let mut state = env.state(&kind);
        state["built"] = J::Null;
        env.save_state(&kind, &state)?;
        return Ok(json!({"ok": false, "kind": kind, "errors": compile_errors(&out.stderr)}));
    }
    let artefact =
        out.stdout.lines().map(str::trim).find(|l| l.ends_with(".wasm")).map(PathBuf::from).ok_or_else(
            || format!("weave-dev build named no .wasm artefact: {}", util::chars(&out.stdout, 500)),
        )?;
    let wasm = env.wasm(&kind);
    std::fs::create_dir_all(wasm.parent().unwrap_or(Path::new("."))).map_err(|e| e.to_string())?;
    std::fs::copy(&artefact, &wasm).map_err(|e| format!("{}: {e}", artefact.display()))?;
    write(&env.scratch().join("weave-plugin.toml"), &scratch_manifest(env))?;
    let sha = digest_file(&wasm).unwrap_or_default();
    let mut state = env.state(&kind);
    state["built"] = json!(sha);
    env.save_state(&kind, &state)?;
    Ok(json!({"ok": true, "kind": kind, "sha256": sha, "wasm": wasm, "next": OP_PROVE}))
}

fn built(env: &NodeDevEnv, kind: &str) -> Result<(J, String), String> {
    env.spec(kind)?;
    let state = env.state(kind);
    let sha = state["built"].as_str().unwrap_or_default().to_string();
    if sha.is_empty() || digest_file(&env.wasm(kind)).as_deref() != Some(sha.as_str()) {
        return Err(format!("'{kind}' has no current build. Call {OP_BUILD} first."));
    }
    Ok((state, sha))
}

async fn prove(env: &NodeDevEnv, a: &Args, control: &RunControl) -> Res {
    let kind = util::s(a, "kind", "");
    let (mut state, sha) = built(env, &kind)?;
    let set = env.scratch().to_string_lossy().into_owned();
    let t = Duration::from_secs(300);
    let check = weave_dev(env, vec!["check".into(), set.clone(), "--json".into()], control, t).await?;
    let conform = weave_dev(
        env,
        vec!["conform".into(), set, "--component".into(), env.component(&kind), "--json".into()],
        control,
        t,
    )
    .await?;
    let mut found = findings(&check.stdout);
    found.extend(findings(&conform.stdout));
    let errors = errors_of(&found);
    let ok = errors.is_empty() && check.code == Some(0) && conform.code == Some(0);
    let mut out = json!({"ok": ok, "kind": kind, "sha256": sha, "errors": errors, "findings": found});
    if !ok && errors_of(&found).is_empty() {
        out["stderr"] = json!(util::chars(format!("{}{}", check.stderr, conform.stderr).trim(), 2000));
    }
    state["proven"] = if ok { json!(sha) } else { J::Null };
    env.save_state(&kind, &state)?;
    if ok {
        out["next"] = json!(OP_LOAD);
    }
    Ok(out)
}

fn loaded_scratch(c: &WeaveControlClient, env: &NodeDevEnv) -> Result<Option<J>, String> {
    let l = c.call_blocking("plugins.list", json!({})).map_err(|e| e.to_string())?;
    let me = env.scratch().canonicalize().unwrap_or_else(|_| env.scratch());
    Ok(l["sets"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|s| {
            s["dir"]
                .as_str()
                .map(|d| Path::new(d).canonicalize().unwrap_or_else(|_| d.into()) == me)
                .unwrap_or(false)
        })
        .cloned())
}

fn load(env: &NodeDevEnv, c: &WeaveControlClient, a: &Args) -> Res {
    let kind = util::s(a, "kind", "");
    let (mut state, sha) = built(env, &kind)?;
    if state["proven"].as_str() != Some(sha.as_str()) {
        return Err(format!(
            "Prove the kernel first ({OP_PROVE}); an unproven build is not offered to the user for loading."
        ));
    }
    let comp = env.component(&kind);
    env.pins.pin(&comp, &env.wasm(&kind), "approval", &format!("approved for {OP_LOAD}"))?;
    let set = loaded_scratch(c, env)?;
    let has_comp = set.as_ref().is_some_and(|s| {
        s["components"].as_array().into_iter().flatten().any(|x| x["id"].as_str() == Some(&comp))
    });
    let (how, answer) = match (&set, has_comp) {
        (Some(s), true) => {
            let id = s["id"].as_str().unwrap_or(SCRATCH_SET);
            ("reloaded", c.call_blocking("plugins.reload", json!({"set": id, "component": comp})))
        }
        (Some(s), false) => {
            // A new component in a loaded set: the set is loaded again.
            let id = s["id"].as_str().unwrap_or(SCRATCH_SET).to_string();
            let _ = c.call_blocking("plugins.unload", json!({"set": id}));
            ("loaded", c.call_blocking("plugins.load", json!({"roots": [env.scratch()]})))
        }
        (None, _) => ("loaded", c.call_blocking("plugins.load", json!({"roots": [env.scratch()]}))),
    };
    let answer = answer.map_err(|e| e.to_string())?;
    let lines: Vec<J> =
        answer["sets"].as_array().or_else(|| answer["reports"].as_array()).cloned().unwrap_or_default();
    if let Some(bad) = lines.iter().find(|l| l["outcome"] == "refused") {
        return Ok(json!({"ok": false, "kind": kind, "refused": bad}));
    }
    let kinds = loaded_scratch(c, env)?.map(|s| s["kinds"].clone()).unwrap_or(json!([]));
    // The name place_node takes: the kind as the compact `graph.kinds` index
    // lists it. A declaration has no `provider`/`source` field to filter on any
    // more: the set's kind is found by its name (exact or namespaced).
    let found = c
        .call_blocking("graph.kinds", json!({"query": kind, "detail": "index"}))
        .map_err(|e| e.to_string())?;
    let placed_as = found["kinds"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|d| {
            d["name"].as_str() == Some(&kind)
                || d["kind"]
                    .as_str()
                    .is_some_and(|k| k == kind || k.ends_with(&format!(":{kind}")) || k.ends_with(&kind))
        })
        .find_map(|d| d["kind"].as_str().map(String::from));
    state["loaded"] = json!(sha);
    env.save_state(&kind, &state)?;
    Ok(json!({"ok": placed_as.is_some(), "kind": kind, "how": how, "sha256": sha, "placed_as": placed_as,
              "unreviewed": true, "kinds": kinds, "next": OP_BENCH}))
}

async fn bench(env: &NodeDevEnv, a: &Args, control: &RunControl) -> Res {
    let kind = util::s(a, "kind", "");
    let (mut state, sha) = built(env, &kind)?;
    let spec = env.spec(&kind)?;
    let runs = util::i(a, "runs", 20).clamp(1, 1000);
    let set = env.scratch().to_string_lossy().into_owned();
    let out = weave_dev(
        env,
        vec!["bench".into(), set, "--runs".into(), runs.to_string(), "--json".into()],
        control,
        Duration::from_secs(300),
    )
    .await?;
    let mine: Vec<J> =
        findings(&out.stdout).into_iter().filter(|f| f["kind"].as_str() == Some(&kind)).collect();
    let median = mine
        .iter()
        .filter_map(|f| f["message"].as_str())
        .filter_map(|m| m.strip_prefix("median ")?.split(' ').next()?.parse::<f64>().ok())
        .fold(None, |acc: Option<f64>, v| Some(acc.map_or(v, |a| a.max(v))));
    let budget = spec["budget_ms"].as_f64().unwrap_or(0.0);
    let met = median.is_some() && (budget <= 0.0 || median.unwrap_or(f64::MAX) <= budget);
    state["benched"] = if met { json!(sha) } else { J::Null };
    state["bench"] = json!({"median_ms": median, "budget_ms": budget, "runs": runs});
    env.save_state(&kind, &state)?;
    Ok(json!({"ok": met, "kind": kind, "median_ms": median, "budget_ms": budget, "met": met,
              "findings": mine, "next": if met { OP_PROMOTE } else { OP_WRITE_KERNEL }}))
}

/// What is missing before *kind* may be promoted.
pub fn ready(env: &NodeDevEnv, kind: &str) -> Vec<String> {
    let Ok((state, sha)) = built(env, kind) else { return vec!["a current build".into()] };
    let mut missing = vec![];
    if state["proven"].as_str() != Some(sha.as_str()) {
        missing.push("a proof of this build".into());
    }
    if state["benched"].as_str() != Some(sha.as_str()) {
        missing.push("a bench of this build that meets the budget".into());
    }
    missing
}

/// Take *kind* out of the scratch set, and out of a Weave that has it
/// loaded, so the promoted set can claim it.
fn leave_scratch(env: &NodeDevEnv, c: Option<&WeaveControlClient>, kind: &str) -> Result<bool, String> {
    let _ = std::fs::remove_file(env.wasm(kind));
    let manifest = scratch_manifest(env);
    let left = manifest.contains("[[component]]");
    write(&env.scratch().join("weave-plugin.toml"), &manifest)?;
    let Some(c) = c.filter(|c| c.has("plugins.unload")) else { return Ok(false) };
    let Some(set) = loaded_scratch(c, env)? else { return Ok(true) };
    let id = set["id"].as_str().unwrap_or(SCRATCH_SET);
    c.call_blocking("plugins.unload", json!({"set": id})).map_err(|e| e.to_string())?;
    if left {
        c.call_blocking("plugins.load", json!({"roots": [env.scratch()]})).map_err(|e| e.to_string())?;
    }
    Ok(true)
}

fn promote(env: &NodeDevEnv, c: Option<&WeaveControlClient>, a: &Args) -> Res {
    let kind = util::s(a, "kind", "");
    let set_id = util::s(a, "set_id", "");
    check_ident(&set_id, "set id")?;
    if set_id.starts_with("scratch") {
        return Err("Promote into a real set, not a scratch one.".into());
    }
    let missing = ready(env, &kind);
    if !missing.is_empty() {
        return Err(format!("Not ready to promote: {}.", missing.join("; ")));
    }
    let dest = env.promote_root.join(&set_id);
    let file = format!("{}.wasm", snake(&kind));
    std::fs::create_dir_all(dest.join("bin")).map_err(|e| e.to_string())?;
    std::fs::copy(env.wasm(&kind), dest.join("bin").join(&file)).map_err(|e| e.to_string())?;
    let manifest = dest.join("weave-plugin.toml");
    let mut text = std::fs::read_to_string(&manifest).unwrap_or_else(|_| {
        format!(
            "format = \"weave-plugin 1.1\"\n\n[plugin]\npublisher = \"local\"\nid = \"{set_id}\"\nversion = \"0.1.0\"\nweave = \">=0.1, <0.2\"\nname = \"{set_id}\"\n"
        )
    });
    let comp = format!("{set_id}.{}", snake(&kind));
    if !text.contains(&format!("id = \"{comp}\"")) {
        text += &format!(
            "\n[[component]]\nid = \"{comp}\"\nprovider = \"wasm\"\npath = \"bin/{file}\"\ncontract = \"weave-node 2.0\"\nnodes = [\"{kind}\"]\n"
        );
    }
    write(&manifest, &text)?;
    env.pins.pin(&set_id, &dest, "approval", &format!("promoted {kind}"))?;
    let moved = leave_scratch(env, c, &kind)?;
    let mut state = env.state(&kind);
    state["promoted"] = json!({"set": set_id, "dir": dest});
    env.save_state(&kind, &state)?;
    let note = if moved {
        format!("It left the scratch set; load_suite '{set_id}' loads it now, and Weave loads {} at its next start.", env.promote_root.display())
    } else {
        format!("It moves with Weave's next session, which loads {}.", env.promote_root.display())
    };
    Ok(json!({"kind": kind, "set": set_id, "dir": dest, "component": comp, "moved": moved, "note": note}))
}

fn status(env: &NodeDevEnv, a: &Args) -> Res {
    let one = util::s(a, "kind", "");
    let kinds = if one.is_empty() { env.kinds() } else { vec![one] };
    let rows: Vec<J> = kinds
        .iter()
        .map(|k| {
            let state = env.state(k);
            let sha = state["built"].as_str().unwrap_or_default();
            let at = |step: &str| !sha.is_empty() && state[step].as_str() == Some(sha);
            json!({"kind": k, "declared": env.kind_dir(k).join("spec.json").is_file(),
                   "scaffolded": env.crate_dir(k).join("Cargo.toml").is_file(),
                   "built": !sha.is_empty(), "proven": at("proven"), "loaded": at("loaded"),
                   "benched": at("benched"), "bench": state["bench"], "promoted": state["promoted"],
                   "missing": ready(env, k)})
        })
        .collect();
    Ok(json!({"workspace": env.workspace, "kinds": rows}))
}

/// Python's `NodeDevResult`.
fn reply(op: &str, r: Res) -> Result<String, String> {
    match r {
        Ok(v) => {
            let ok = v["ok"].as_bool().unwrap_or(true);
            util::out(json!({"ok": ok, "op": op, "result": v, "message": ""}))
        }
        Err(m) => util::out(json!({"ok": false, "op": op, "result": {}, "message": m})),
    }
}

fn port_schema(types: &[&str], param: bool) -> J {
    let mut p = json!({
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "A snake_case identifier."},
            "datatype": {"type": "string", "enum": types},
            "description": {"type": "string"},
        },
        "required": ["name", "datatype"],
    });
    if param {
        p["properties"]["default"] = json!({"description": "Its default value."});
        p["properties"]["minimum"] = json!({"type": "number"});
        p["properties"]["maximum"] = json!({"type": "number"});
        p["required"] = json!(["name", "datatype", "default"]);
    }
    json!({"type": "array", "items": p})
}

fn kind_arg() -> (&'static str, J) {
    ("kind", string("The declared kind."))
}

/// The ten node-dev tools. `load` and `promote` need a Weave, found in
/// *slot*'s binding.
pub fn node_dev_tools(env: NodeDevEnv, slot: &GraphSlot) -> Vec<Arc<dyn Tool>> {
    enum Body {
        Sync(fn(&NodeDevEnv, &Args) -> Res),
        Weave(fn(&NodeDevEnv, &WeaveControlClient, &Args) -> Res),
        MaybeWeave(fn(&NodeDevEnv, Option<&WeaveControlClient>, &Args) -> Res),
        Async(fn(NodeDevEnv, Args, RunControl) -> futures_box::Fut),
    }
    let mk = |name: &'static str, desc: &str, schema: J, floor: Floor, body: Body| -> Arc<dyn Tool> {
        let timeout = env.build_timeout + Duration::from_secs(30);
        let (env, slot) = (env.clone(), slot.clone());
        let body = Arc::new(body);
        let mut t = FnTool::new(name, desc, schema, move |a: Args, ctx| {
            let (env, slot, body) = (env.clone(), slot.clone(), body.clone());
            async move {
                let r = match &*body {
                    Body::Sync(f) => {
                        let f = *f;
                        tokio::task::spawn_blocking(move || f(&env, &a)).await.map_err(|e| e.to_string())?
                    }
                    Body::Weave(f) => {
                        let f = *f;
                        let Some(b) = slot.get() else {
                            return reply(name, Err("No Weave is bound to this run through its control API, so nothing can be loaded.".into()));
                        };
                        let c = b.seam.client.clone();
                        tokio::task::spawn_blocking(move || f(&env, &c, &a)).await.map_err(|e| e.to_string())?
                    }
                    Body::MaybeWeave(f) => {
                        let f = *f;
                        let c = slot.get().map(|b| b.seam.client.clone());
                        tokio::task::spawn_blocking(move || f(&env, c.as_ref(), &a)).await.map_err(|e| e.to_string())?
                    }
                    Body::Async(f) => f(env, a, ctx.control.clone()).await,
                };
                reply(name, r)
            }
        })
        .floor(floor)
        .sequential();
        if floor == Floor::Process {
            t = t.timeout(timeout);
        }
        t.arc()
    };
    let kind_only = object(&[kind_arg()], &["kind"]);
    vec![
        mk(
            OP_DECLARE,
            "Declare a new compute node: ports, params, examples and a time budget. The declaration must lint clean before any code is written.\n\nStep 1 of node-dev.\n- Examples need expected outputs: they are the conformance cases and the oracle.\n- budget_ms is per evaluation on the examples (0: none).\n- Re-declaring a kind starts its later steps over.",
            object(
                &[
                    ("kind", string("CamelCase kind name, e.g. 'SumSquares'.")),
                    ("description", string("What it computes, one sentence.")),
                    ("inputs", port_schema(&PORT_TYPES, false)),
                    ("outputs", port_schema(&PORT_TYPES, false)),
                    ("params", port_schema(&PARAM_TYPES, true)),
                    ("examples", json!({"type": "array", "minItems": 1, "items": {"type": "object"},
                        "description": "Cases with expected outputs: {'inputs': {...}, 'params': {...}, 'outputs': {...}}."})),
                    ("budget_ms", json!({"type": "number", "default": 0.0, "description": "Time budget per evaluation, ms (0: none)."})),
                    ("category", json!({"type": "string", "default": "Generated"})),
                ],
                &["kind", "description", "outputs", "examples"],
            ),
            Floor::Mutating,
            Body::Sync(declare),
        ),
        mk(
            OP_REFERENCE,
            "How a Weave node is written in Rust: the SDK's attributes and types, and for a declared kind its declaration and current src/lib.rs.\n\nRead this before writing the kernel.",
            object(&[("kind", json!({"type": "string", "default": "", "description": "A declared kind, or empty for the guide only."}))], &[]),
            Floor::ReadOnly,
            Body::Sync(reference),
        ),
        mk(
            OP_SCAFFOLD,
            "Scaffold the kind's Rust crate from its declaration and return src/lib.rs.\n\nStep 2. Keep the struct, its attributes and the export; fill in compute.",
            kind_only.clone(),
            Floor::Mutating,
            Body::Async(|e, a, c| Box::pin(async move { scaffold(&e, &a, &c).await })),
        ),
        mk(
            OP_WRITE_KERNEL,
            "Write the kernel's src/lib.rs (the whole file).\n\nStep 3. Then build it.",
            object(&[kind_arg(), ("source", string("The whole src/lib.rs, starting from the scaffold."))], &["kind", "source"]),
            Floor::Mutating,
            Body::Sync(write_kernel),
        ),
        mk(
            OP_BUILD,
            "Build the kernel (cargo, release) as a WASM component into the scratch_wasm set.\n\nStep 4.\n- A compile error comes back with its location; fix and build again.\n- WASM only: an agent-written node runs sandboxed until a person promotes it.",
            kind_only.clone(),
            Floor::Process,
            Body::Async(|e, a, c| Box::pin(async move { build(&e, &a, &c).await })),
        ),
        mk(
            OP_PROVE,
            "Prove the build: lint the set and its declarations (tier 1), then run every example on the build and compare (tier 2).\n\nStep 5. A failing example comes back as an error finding with what it got.",
            kind_only.clone(),
            Floor::Process,
            Body::Async(|e, a, c| Box::pin(async move { prove(&e, &a, &c).await })),
        ),
        mk(
            OP_LOAD,
            "Hot-load the proven build into Weave's scratch_wasm set; the user is asked first, every time.\n\nStep 6a.\n- Only a proven build is offered.\n- Its kinds load as unreviewed; a second load reloads in place.",
            kind_only.clone(),
            Floor::Load,
            Body::Weave(load),
        ),
        mk(
            OP_BENCH,
            "Time the build's examples; says whether the budget is met.\n\nStep 6b. Not met: improve, build, prove, load, bench.",
            object(&[kind_arg(), ("runs", util::integer("Runs per example.", 20, Some(1), Some(1000)))], &["kind"]),
            Floor::Process,
            Body::Async(|e, a, c| Box::pin(async move { bench(&e, &a, &c).await })),
        ),
        mk(
            OP_PROMOTE,
            "Ask the user to sign off and promote the kind from the scratch set into a real plugin set (still WASM).\n\nStep 7.\n- Only after build, proof and bench have passed on the same build.\n- The user decides. Promotion to native code is theirs alone, in the Grant Manager.",
            object(&[kind_arg(), ("set_id", string("The plugin set to promote into (an identifier, not 'scratch').")) ], &["kind", "set_id"]),
            Floor::Load,
            Body::MaybeWeave(promote),
        ),
        mk(
            OP_STATUS,
            "Where each node-dev kind stands: its steps, its bench, and what is still missing.",
            object(&[("kind", json!({"type": "string", "default": "", "description": "One kind, or empty for all."}))], &[]),
            Floor::ReadOnly,
            Body::Sync(status),
        ),
    ]
}

mod futures_box {
    pub type Fut = std::pin::Pin<Box<dyn std::future::Future<Output = super::Res> + Send>>;
}
