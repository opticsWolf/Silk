// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.tool_loader` (§20, M-S10): form **D** — a declaration and a kernel.
//!
//! One sandboxed WASI Preview 2 component, loaded as a set of agent tools. The
//! work is `SilkRuntime`'s: [`ToolLoader`](silk_tools::wasm::ToolLoader) reads the
//! bytes, checks them against the pin a person approved, compiles the component
//! once per `(name, digest)` and binds it to a [`Sandbox`]. This kernel decides
//! *when* that may happen and says in one sentence why it did not.
//!
//! ## Standing Rule 4: nothing side-effecting runs unpinned
//!
//! A WASM call is code, so the four checks below run **in this order** and any one
//! of them stops the load:
//!
//! 1. **the file is there** — a path that is not a file is a refusal, not a
//!    compile error;
//! 2. **the bytes are what was approved** — `expected_sha256`, when a person
//!    filled it in, must equal the SHA-256 of the file on disk;
//! 3. **the pin store agrees** — `require_pin` (on by default) asks the runtime's
//!    [`PinStore`] for a pin filed under the component's name, and compares the
//!    pin's digest for that file name with the one just computed;
//! 4. **the loader agrees again** — `ToolLoader::load` re-reads the bytes and
//!    re-checks them against the pin, so a file replaced between step 2 and the
//!    compile is refused rather than compiled (D3, D77).
//!
//! Then, and only then, is the component compiled and bound. `require_pin` can be
//! turned off by a person, and is documented as what it is: the switch that lets
//! code nobody approved load.
//!
//! ## What the sandbox is
//!
//! The preopens come from the wired `file_permissions` grant, and **nothing at
//! all** when nothing is wired: a component does not need to see the folder it was
//! loaded from to run, and opening it read-write because it happens to sit there
//! is how a tool acquires a project it was never granted.
//!
//! ## What this node does *not* do
//!
//! It does not call anything. Loading names the functions and offers them on a
//! `silk_toolset` wire; each call is a run's business, made through the toolbox
//! with the approval its floor asks for.

use std::path::{Path, PathBuf};

use serde_json::{json, Value};
use silk_sandbox::pins::digest_file;
use silk_sandbox::{FileGrants, Sandbox};

use crate::kernel::{NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::ports;
use crate::registry::KindEntry;

use super::controls;
use super::file_path;
use super::parse_declaration;

/// The kind's declaration (`declarations/silk.tool_loader.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.tool_loader.json");

/// The path control, the three decisions, and the two display names.
pub const COMPONENT: &str = "component_path";
pub const FLOOR: &str = "approval_floor";
pub const REQUIRE_PIN: &str = "require_pin";
pub const EXPECTED: &str = "expected_sha256";
pub const DISPLAY: &str = "display_status";

/// The port the grant arrives on, and the output the line is written to.
pub const PERMISSIONS: &str = "permissions";
pub const STATUS: &str = "status";

/// The three floors a person may set, and the one a component starts at.
pub const READ: &str = "read";
pub const WRITE: &str = "write";
pub const EXEC: &str = "exec";
pub const FLOORS: [&str; 3] = [READ, WRITE, EXEC];

/// The suffix a component has to have: a `.wasm` file, by the name a person
/// picked it with. A bare ELF or a `.wat` text is not a component this can bind.
pub const SUFFIX: &str = "wasm";

/// What a node says with no path set.
pub const NO_COMPONENT: &str = "No component: set 'component_path' to a weave:fn@1.0 .wasm component.";

/// What a node says when it has no runtime to check a pin against.
pub const NEEDS_RUNTIME: &str = "This loader needs Silk's runtime: the pin store a component is \
                                  checked against lives there, and nothing is loaded without it.";

/// `silk.tool_loader`'s registry entry.
pub const ENTRY: KindEntry = KindEntry { id: "silk.tool_loader", declaration: DECLARATION, make: new_kernel };

/// A new `silk.tool_loader` kernel: what [`KindEntry::make`] hands a node.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(ToolLoaderKernel)
}

/// The `silk.tool_loader` kernel.
///
/// Stateless in what it reports: the compiled form is the loader's cache, keyed by
/// `(name, digest)`, and re-checked on every load — so a node that is reopened
/// re-reads the bytes rather than trusting a decision made in another session.
#[derive(Debug, Default)]
pub struct ToolLoaderKernel;

impl SilkKernel for ToolLoaderKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let floor = floor_of(&controls::text_trimmed(inputs, FLOOR, EXEC)?)?;
        let verdict = inspect(inputs, cx, floor)?;
        cx.display(DISPLAY, json!(verdict.status));
        let tools = verdict.tools.clone();
        Ok(Outputs::new()
            .with("toolset", verdict.toolset)
            .with("tools", Value::Array(tools))
            .with(STATUS, json!(verdict.status)))
    }
}

/// What one evaluation decided, in the four things the ports carry.
#[derive(Clone, Debug, PartialEq)]
pub struct Verdict {
    /// The descriptor a toolbox accepts, or `None` when nothing was loaded.
    pub toolset: Value,
    /// The functions the component exports, as tool descriptions.
    pub tools: Vec<Value>,
    /// One sentence: loaded, or why not.
    pub status: String,
}

impl Verdict {
    /// A refusal: no descriptor, no tools, and the sentence.
    pub fn refused(status: impl Into<String>) -> Verdict {
        Verdict { toolset: Value::Null, tools: Vec::new(), status: status.into() }
    }

    /// Whether the component was bound.
    pub fn loaded(&self) -> bool {
        !self.toolset.is_null()
    }
}

/// The four checks, then the load.
fn inspect(inputs: &PortValues, cx: &SilkCx<'_>, floor: &'static str) -> Result<Verdict, NodeError> {
    let asked = controls::text_trimmed(inputs, COMPONENT, "")?;
    if asked.is_empty() {
        return Ok(Verdict::refused(NO_COMPONENT));
    }
    let path = file_path::absolute(&file_path::expand_home(&asked));
    let shown = path.display().to_string();
    if !path.is_file() {
        return Ok(Verdict::refused(format!("{shown} is not a file; nothing was loaded.")));
    }
    if !file_path::has_suffix(&path, &[SUFFIX]) {
        return Ok(Verdict::refused(format!("{shown} is not a .wasm component; nothing was loaded.")));
    }
    let name = file_path::stem(&path);
    let Some(digest) = digest_file(&path) else {
        return Ok(Verdict::refused(format!("cannot read {shown}; nothing was loaded.")));
    };

    // 2. The digest a person wrote down, if they wrote one.
    let expected = controls::text_trimmed(inputs, EXPECTED, "")?;
    if !expected.is_empty() && !expected.eq_ignore_ascii_case(&digest) {
        return Ok(Verdict::refused(format!(
            "'{name}' changed: expected sha256 {expected}, found {digest}. A person has to approve \
             these bytes before they load."
        )));
    }

    // 3. The pin store: an approval is a person's, and it names these bytes.
    let Some(runtime) = cx.runtime() else {
        return Ok(Verdict::refused(NEEDS_RUNTIME));
    };
    let require_pin = controls::flag(inputs, REQUIRE_PIN, true)?;
    if require_pin {
        let Some(pin) = runtime.pins().get(&name) else {
            return Ok(Verdict::refused(format!(
                "'{name}' is not approved; a person has to pin it before it can load."
            )));
        };
        let file = file_path::file_name(&path);
        if pin.digests.get(&file) != Some(&digest) {
            return Ok(Verdict::refused(format!(
                "'{name}' is pinned, but not to these bytes ({digest}). A person has to approve it \
                 again."
            )));
        }
    }

    // 4. The loader's own check, and the compile.
    let sandbox = sandbox_for(inputs, &path)?;
    match runtime.tools.loader().load(&name, &path, &sandbox) {
        Ok(component) => {
            let functions: Vec<Value> = component
                .functions()
                .iter()
                .map(|function| {
                    json!({
                        "name": function.name,
                        "description": function.description,
                        "schema": function.params_schema,
                        "returns": function.returns_schema,
                        "side_effects": function.side_effects,
                    })
                })
                .collect();
            let status = loaded_status(&name, &digest, functions.len(), floor, require_pin);
            let descriptor = toolset(&name, &path, &digest, floor, &functions, require_pin);
            Ok(Verdict { toolset: descriptor, tools: functions, status })
        }
        Err(reason) => Ok(Verdict::refused(format!("'{name}' was refused: {reason}"))),
    }
}

/// The sandbox the component's calls are bound to: the wired grant's rules, and
/// none at all when nothing is wired.
fn sandbox_for(inputs: &PortValues, path: &Path) -> Result<Sandbox, NodeError> {
    let root: PathBuf = path.parent().map(Path::to_path_buf).unwrap_or_else(|| PathBuf::from("."));
    let grants = match inputs.get(PERMISSIONS) {
        Some(value) if !value.is_null() => {
            ports::validate("file_permissions", value).map_err(|error| {
                NodeError::new(format!("'{PERMISSIONS}' is not a grant: {}", error.message))
            })?;
            serde_json::from_value::<FileGrants>(value.clone())
                .map_err(|error| NodeError::new(format!("'{PERMISSIONS}' is not a grant: {error}")))?
        }
        _ => FileGrants::default(),
    };
    Sandbox::with_grants(&root, &grants)
        .map_err(|error| NodeError::new(format!("cannot bind a sandbox for the component: {error}")))
}

/// The floor a control asked for, refused by name when it is none of the three.
pub fn floor_of(asked: &str) -> Result<&'static str, NodeError> {
    let asked = asked.to_ascii_lowercase();
    if asked.is_empty() {
        return Ok(EXEC);
    }
    FLOORS
        .iter()
        .find(|floor| **floor == asked)
        .copied()
        .ok_or_else(|| NodeError::new(format!("'{FLOOR}' is one of {}, not '{asked}'", FLOORS.join(", "))))
}

/// The `silk_toolset` descriptor a loaded component describes.
pub fn toolset(
    name: &str,
    path: &Path,
    digest: &str,
    floor: &str,
    functions: &[Value],
    pinned: bool,
) -> Value {
    json!({
        "recipe": [{
            "source": "wasm",
            "component": name,
            "path": path.display().to_string(),
            "digest": digest,
            "functions": functions.iter().filter_map(|f| f.get("name").cloned()).collect::<Vec<Value>>(),
        }],
        "component": name,
        "path": path.display().to_string(),
        "digest": digest,
        "approval_floor": floor,
        "pinned": pinned,
        "tools": functions.iter().filter_map(|f| f.get("name").cloned()).collect::<Vec<Value>>(),
    })
}

/// The status line: what loaded, against which digest, at which floor.
///
/// Eight hex digits of the digest, not sixty-four: the line is read on a canvas,
/// and the whole digest is on the descriptor and in the file the pin lives in.
pub fn loaded_status(name: &str, digest: &str, functions: usize, floor: &str, pinned: bool) -> String {
    let short: String = digest.chars().take(8).collect();
    let pin = if pinned { "pinned" } else { "not pinned" };
    format!("{name}@{short} loaded · {functions} function(s) · {floor} floor · {pin}")
}
