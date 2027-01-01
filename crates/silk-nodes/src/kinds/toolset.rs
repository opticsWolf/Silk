// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.toolset` (§15.1 row 7): `SilkToolSetNode`, form **C**.
//!
//! The downselection between a ToolBox and an agent: the tree ticks the tools the
//! agents may see, and only they reach the emitted `silk_toolset`. Python's words
//! for why the split exists are the rule here too — *agents accept only toolsets,
//! never the raw toolbox*, so the full registry cannot reach a model by accident.
//!
//! ## What is derived, and from what
//!
//! Python rebuilt the toolset as an independent `ToolBox` from the box's
//! `build_recipe` plus the ticks. A wire carries the description (§5.1), so this
//! kernel emits the **derived recipe**: the upstream box's own entries, then one
//! `tool_selection` entry of its own, which is exactly the entry the box appends
//! when it narrows itself. [`silk_toolbox`](super::toolbox) is what reads it back.
//!
//! ## The grant, and the ceiling
//!
//! `permissions` is a `file_permissions` grant wired in from a Permission node.
//! The box's sandbox roots are the **hard ceiling** (D16): a grant outside them is
//! never honoured, only reported — [`inside_ceiling`] keeps the entries under the
//! ceiling and counts the rest, and the status line says how many were dropped.
//! A grant the port refuses is refused *here*, in one sentence, rather than two
//! nodes later inside a sandbox (D17).
//!
//! ## `allow_all`
//!
//! Python's `allow_all` replaced the ticks with every tool the box offered. Here it
//! replaces them with the box's own ticks and its toolchains' tools: "all of them"
//! is all the box holds, not a second catalog.

use std::collections::BTreeSet;

use serde_json::{json, Map, Value};

use crate::kernel::{NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::ports;
use crate::registry::KindEntry;

use super::controls;
use super::mount;
use super::parse_declaration;
use super::toolbox;

/// The kind's declaration (`declarations/silk.toolset.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.toolset.json");

/// What `compute` says with nothing wired into `toolbox`, Python's own sentence.
pub const NO_TOOLBOX: &str = "No toolbox connected.";

/// The level that asks for no narrowing at all (`_LEVEL_AS_TOOLBOX`).
pub const AS_TOOLBOX: &str = "as_toolbox";

/// `silk.toolset`'s registry entry.
pub const ENTRY: KindEntry = KindEntry { id: "silk.toolset", declaration: DECLARATION, make: new_kernel };

/// A new `silk.toolset` kernel: what [`KindEntry::make`] hands a node.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(ToolsetKernel)
}

/// A path with one spelling, for comparing a grant against a ceiling.
///
/// Windows accepts both separators and ignores case; POSIX does neither. Both
/// rules are applied unconditionally, which can only ever keep a grant that is
/// inside the ceiling on one platform and inside it on the other as well.
pub fn normalise(path: &str) -> String {
    path.trim().replace('\\', "/").trim_end_matches('/').to_ascii_lowercase()
}

/// Whether *path* is under one of *roots*.
pub fn under(path: &str, roots: &[String]) -> bool {
    let path = normalise(path);
    if path.is_empty() {
        return false;
    }
    roots.iter().any(|root| {
        let root = normalise(root);
        !root.is_empty() && (path == root || path.starts_with(&format!("{root}/")))
    })
}

/// *grant* with the entries the box's ceiling does not cover removed, and how
/// many were removed (Python's `split_by_ceiling`).
///
/// A grant with no `entries` (a root and its roots, which is what a grant may be)
/// is inside by definition: there is nothing per-path to refuse.
pub fn inside_ceiling(grant: &Value, roots: &[String]) -> (Value, usize) {
    let Some(map) = grant.as_object() else {
        return (grant.clone(), 0);
    };
    let Some(entries) = map.get("entries").and_then(Value::as_array) else {
        return (grant.clone(), 0);
    };
    let mut kept: Vec<Value> = Vec::new();
    let mut dropped = 0;
    for entry in entries {
        match entry.get("path").and_then(Value::as_str) {
            Some(path) if under(path, roots) => kept.push(entry.clone()),
            // An entry with no path is not a path outside the ceiling; it is a
            // grant with nothing to honour, and the port has already refused it.
            Some(_) => dropped += 1,
            None => {}
        }
    }
    let mut out: Map<String, Value> = map.clone();
    out.insert("entries".to_string(), Value::Array(kept));
    (Value::Object(out), dropped)
}

/// The tools a box holds: what is ticked in it.
///
/// Its `offered` list is every tool that was *ever* ticked. Reading that one
/// handed a tool on after it had been unticked; it is only the fallback for a
/// descriptor without ticks, built by hand.
pub fn available(toolbox: &Value) -> Vec<String> {
    if toolbox.get("selection").is_some_and(Value::is_array) {
        toolbox::selection_of(toolbox)
    } else {
        toolbox::offered_of(toolbox)
    }
}

/// The level this toolset grants: the wanted one, or the box's if it is wider.
///
/// Python's `narrow_okf_level`: a toolset may only ever lower the box's level.
/// Returns the level and whether the box's ceiling had to hold it down.
pub fn effective_level(wanted: &str, box_level: &str) -> (String, bool) {
    let wanted = if wanted == "as ToolBox" { AS_TOOLBOX } else { wanted };
    let rank = |level: &str| toolbox::OKF_LEVELS.iter().position(|known| *known == level);
    match (rank(wanted), rank(box_level)) {
        (Some(wanted), Some(ceiling)) if wanted > ceiling => (box_level.to_string(), true),
        (Some(_), _) => (wanted.to_string(), false),
        // "as ToolBox", or a word the row does not offer: the box's own level.
        _ => (box_level.to_string(), false),
    }
}

/// The tools the selection keeps: what is ticked and offered, sorted
/// (Python's `sorted((set(checked) & available) - dropped)`).
///
/// The tick lists know `run_python` and not `run_python_2`, which is the same
/// command of a second toolchain: one tick stands for both.
pub fn selected(checked: &[String], available: &[String]) -> Vec<String> {
    let checked: BTreeSet<&str> = checked.iter().map(String::as_str).collect();
    let ticked = |name: &str| {
        checked.contains(name)
            || name.rsplit_once('_').is_some_and(|(first, number)| {
                number.parse::<u32>().is_ok()
                    && silk_tools::toolchain::is_command(first)
                    && checked.contains(first)
            })
    };
    let kept: BTreeSet<String> = available.iter().filter(|name| ticked(name)).cloned().collect();
    kept.into_iter().collect()
}

/// The ticks the box does not offer, sorted: remembered, and reported.
pub fn unavailable(checked: &[String], available: &[String]) -> Vec<String> {
    let available: BTreeSet<&String> = available.iter().collect();
    let names: BTreeSet<String> = checked.iter().filter(|name| !available.contains(name)).cloned().collect();
    names.into_iter().collect()
}

/// The status line: how many of how many, the notes, the level, the names.
///
/// Python built the same sentence out of one `sandbox_note`; the one difference is
/// that a wired grant there *replaced* the "unavailable (kept)" note, so this line
/// keeps both — a tool a preset named and the box no longer offers is worth saying
/// whether or not a grant came with it.
pub fn status(
    selected: &[String],
    available: usize,
    unavailable: &[String],
    sandbox: bool,
    dropped: usize,
    level: Option<(&str, bool)>,
) -> String {
    let mut line = format!("{}/{} tools selected", selected.len(), available);
    if !unavailable.is_empty() {
        line.push_str(&format!(" · {} unavailable (kept): {}", unavailable.len(), unavailable.join(", ")));
    }
    if sandbox {
        line.push_str(" · own sandbox");
    }
    if dropped > 0 {
        line.push_str(&format!(" · {dropped} path(s) outside the sandbox ceiling ignored"));
    }
    if let Some((level, narrowed)) = level {
        line.push_str(&format!(" · knowledge: {level}"));
        if narrowed {
            line.push_str(" (the ToolBox's ceiling)");
        }
    }
    line.push_str(": ");
    if selected.is_empty() {
        line.push_str("none");
    } else {
        line.push_str(&selected.join(", "));
    }
    line
}

/// The `silk_toolset` descriptor one toolset describes.
pub fn descriptor(
    toolbox: &Value,
    selection: &[String],
    available: &[String],
    unavailable: &[String],
    allow_all: bool,
    level: &str,
    permissions: &Value,
) -> Value {
    let mut recipe = toolbox::recipe_of(toolbox);
    recipe.push(toolbox::derived_entry(selection, available));
    json!({
        "recipe": recipe,
        // The agent builds its sandbox from these: without them it has no
        // folder, and no file tool at all.
        "roots": toolbox::sandbox_roots(toolbox),
        "selection": selection,
        "unavailable": unavailable,
        "allow_all": allow_all,
        "knowledge": {"level": level, "from": toolbox::level_of(toolbox)},
        "permissions": permissions,
        "workspace": toolbox.get("workspace").cloned().unwrap_or(Value::Null),
        "mcp": toolbox.get("mcp").cloned().unwrap_or(Value::Null),
    })
}

/// The kernel.
#[derive(Debug, Default)]
pub struct ToolsetKernel;

impl SilkKernel for ToolsetKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let toolbox = inputs.get("toolbox").cloned().unwrap_or(Value::Null);
        if !ports::truthy(&toolbox) {
            // Python's `toolbox is None`: a node to wire, not a failed node.
            cx.display("status", json!(NO_TOOLBOX));
            return Ok(Outputs::new().with("toolset", Value::Null).with("permissions", Value::Null));
        }
        if let Err(error) = ports::validate("silk_toolbox", &toolbox) {
            // A box the port refuses is reported rather than raised: the canvas
            // already refuses the wire, and this only meets a hand-built one.
            cx.display("status", json!(format!("Invalid toolbox: {}", error.message)));
            return Ok(Outputs::new().with("toolset", Value::Null).with("permissions", Value::Null));
        }

        let available = available(&toolbox);
        let bundle = mount::mcp_of(&toolbox);
        let allow_all = controls::flag(inputs, "allow_all", false)?;
        let mut checked = toolbox::names(inputs, "checked_tools");
        if allow_all {
            // Python's `self._sync_catalog`: every tool the box offers.
            checked = available.clone();
        }

        let grant = inputs.get("permissions").cloned().unwrap_or(Value::Null);
        if let Err(error) = ports::validate("file_permissions", &grant) {
            cx.display("status", json!(format!("Invalid permissions: {}", error.message)));
            return Ok(Outputs::new().with("toolset", Value::Null).with("permissions", Value::Null));
        }
        let wired = ports::truthy(&grant);

        let selection = mount::select_ticks(&checked, &available, &bundle);
        let missing = mount::unavailable_ticks(&checked, &available, &bundle);
        let wanted = controls::text_trimmed(inputs, "knowledge_level", AS_TOOLBOX)?;
        let (level, narrowed) = effective_level(&wanted, &toolbox::level_of(&toolbox));
        let level_note = if wanted.is_empty() || wanted == AS_TOOLBOX || wanted == "as ToolBox" {
            None
        } else {
            Some((level.as_str(), narrowed))
        };

        // The ceiling: the box's own roots refuse a grant outside them (D16).
        let roots = toolbox::sandbox_roots(&toolbox);
        let (permissions, dropped) = inside_ceiling(&grant, &roots);
        let permissions = if wired { permissions } else { Value::Null };
        let mut line = status(&selection, available.len(), &missing, wired, dropped, level_note);
        if bundle.enabled().next().is_some() {
            let live = mount::live_mcp_names_now(cx, &bundle);
            line = mount::append_blocked_note(line, &live, &selection);
        }
        cx.display("status", json!(line));
        Ok(Outputs::new()
            .with(
                "toolset",
                descriptor(&toolbox, &selection, &available, &missing, allow_all, &level, &permissions),
            )
            .with("permissions", permissions))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sinks::RecordingSink;

    fn boxed() -> Value {
        json!({
            "recipe": [{"source": "hooks", "names": ["timing"], "configs": {}}],
            "roots": ["C:/work"],
            "sandbox": {"root_dir": "C:/work", "allowed_paths": ["C:/work"], "max_read_bytes": 524288},
            "selection": ["read_file", "ripgrep_search", "write_file"],
            "offered": ["delete_file", "read_file", "ripgrep_search", "write_file"],
            "knowledge": {"level": "write", "wired": false},
        })
    }

    fn compute(inputs: PortValues) -> (Result<Outputs, NodeError>, Vec<String>) {
        let mut sink = RecordingSink::new();
        let outcome = {
            let mut cx = SilkCx::detached("uid-set", &mut sink);
            ToolsetKernel.compute(&inputs, &mut cx)
        };
        let statuses: Vec<String> =
            sink.displays("status").into_iter().filter_map(Value::as_str).map(str::to_string).collect();
        (outcome, statuses)
    }

    #[test]
    fn no_toolbox_is_a_node_to_wire() {
        let (outcome, statuses) = compute(PortValues::new());
        let outputs = outcome.expect("nothing to refine is not a failure");
        assert!(outputs.get("toolset").expect("toolset").is_null());
        assert!(outputs.get("permissions").expect("permissions").is_null());
        assert_eq!(statuses, [NO_TOOLBOX]);
        // An empty map is Python's absent too.
        let (outcome, statuses) = compute(PortValues::new().with("toolbox", json!({})));
        assert!(outcome.expect("nothing").get("toolset").expect("toolset").is_null());
        assert_eq!(statuses, [NO_TOOLBOX]);
    }

    #[test]
    fn a_ticked_subset_is_the_toolset_and_the_recipe_carries_the_derivation() {
        let inputs = PortValues::new()
            .with("toolbox", boxed())
            .with("checked_tools", json!(["read_file", "write_file", "gone_tool"]));
        let (outcome, statuses) = compute(inputs);
        let outputs = outcome.expect("a toolset");
        let toolset = outputs.get("toolset").expect("toolset");
        assert_eq!(toolset["selection"], json!(["read_file", "write_file"]));
        assert_eq!(toolset["unavailable"], json!(["gone_tool"]));
        assert_eq!(
            toolbox::sandbox_roots(toolset),
            ["C:/work"],
            "the agent's file tools need the box's folder"
        );
        assert_eq!(toolset["allow_all"], false);
        assert_eq!(toolset["knowledge"]["level"], "write");
        assert_eq!(toolset["knowledge"]["from"], "write");
        assert_eq!(toolset["recipe"].as_array().expect("a list").len(), 2);
        assert_eq!(toolset["recipe"][0]["source"], "hooks");
        assert_eq!(toolset["recipe"][1]["source"], "tool_selection");
        assert_eq!(toolset["recipe"][1]["offered"], json!(["read_file", "ripgrep_search", "write_file"]));
        ports::validate("silk_toolset", toolset).expect("a silk_toolset");
        assert_eq!(statuses, ["2/3 tools selected · 1 unavailable (kept): gone_tool: read_file, write_file"]);
    }

    #[test]
    fn a_toolbox_workspace_travels_on_to_the_toolset() {
        let workspace_value = json!({
            "project": "C:/project",
            "folder": "C:/shared-worktree",
            "branch": "feature/one",
            "shared": true
        });
        let mut boxed = boxed();
        boxed["workspace"] = workspace_value.clone();
        let inputs = PortValues::new().with("toolbox", boxed).with("checked_tools", json!(["read_file"]));
        let (outcome, _statuses) = compute(inputs);
        let toolset = outcome.expect("a toolset").get("toolset").cloned().expect("toolset");
        assert_eq!(toolset["workspace"], workspace_value);
        assert_eq!(
            toolbox::workspace_of(&toolset),
            crate::workspace::Workspace::from_value(&workspace_value).unwrap()
        );
    }

    #[test]
    fn allow_all_takes_every_tool_the_box_offers() {
        let inputs = PortValues::new()
            .with("toolbox", boxed())
            .with("checked_tools", json!(["read_file"]))
            .with("allow_all", true);
        let (outcome, statuses) = compute(inputs);
        let toolset = outcome.expect("a toolset").get("toolset").cloned().expect("toolset");
        assert_eq!(toolset["selection"], json!(["read_file", "ripgrep_search", "write_file"]));
        assert_eq!(toolset["allow_all"], true);
        assert_eq!(statuses, ["3/3 tools selected: read_file, ripgrep_search, write_file"]);
    }

    #[test]
    fn an_empty_selection_keeps_nothing_and_says_so() {
        let (outcome, statuses) = compute(PortValues::new().with("toolbox", boxed()));
        let toolset = outcome.expect("a toolset").get("toolset").cloned().expect("toolset");
        assert_eq!(toolset["selection"], json!([]));
        assert_eq!(statuses, ["0/3 tools selected: none"]);
    }

    #[test]
    fn a_level_only_ever_lowers_the_boxes() {
        assert_eq!(effective_level("read", "write"), ("read".to_string(), false));
        assert_eq!(effective_level("curate", "write"), ("write".to_string(), true));
        assert_eq!(effective_level(AS_TOOLBOX, "curate"), ("curate".to_string(), false));
        assert_eq!(effective_level("as ToolBox", "curate"), ("curate".to_string(), false));
        assert_eq!(effective_level("telepathy", "read"), ("read".to_string(), false));
    }

    #[test]
    fn a_lowered_level_is_named_on_the_status_line() {
        let inputs = PortValues::new()
            .with("toolbox", boxed())
            .with("checked_tools", json!(["read_file"]))
            .with("knowledge_level", "curate");
        let (_outcome, statuses) = compute(inputs);
        assert_eq!(statuses, ["1/3 tools selected · knowledge: write (the ToolBox's ceiling): read_file"]);
        // "as ToolBox" says nothing: the level is the box's own.
        let inputs = PortValues::new()
            .with("toolbox", boxed())
            .with("checked_tools", json!(["read_file"]))
            .with("knowledge_level", AS_TOOLBOX);
        let (_outcome, statuses) = compute(inputs);
        assert_eq!(statuses, ["1/3 tools selected: read_file"]);
    }

    #[test]
    fn a_grant_inside_the_ceiling_is_carried_and_one_outside_is_reported() {
        let grant = json!({
            "root": "C:/work",
            "entries": [
                {"path": "C:/work/notes", "mode": "read"},
                {"path": "C:/elsewhere", "mode": "read_write"},
            ],
        });
        let inputs = PortValues::new()
            .with("toolbox", boxed())
            .with("checked_tools", json!(["read_file"]))
            .with("permissions", grant);
        let (outcome, statuses) = compute(inputs);
        let outputs = outcome.expect("a toolset");
        let permissions = outputs.get("permissions").expect("permissions").clone();
        assert_eq!(permissions["entries"].as_array().expect("a list").len(), 1);
        assert_eq!(permissions["entries"][0]["path"], "C:/work/notes");
        assert_eq!(permissions["root"], "C:/work");
        ports::validate("file_permissions", &permissions).expect("a file grant");
        assert_eq!(
            statuses,
            ["1/3 tools selected · own sandbox · 1 path(s) outside the sandbox ceiling ignored: read_file"]
        );
        // The descriptor states the grant the toolset actually carries.
        assert_eq!(
            outputs.get("toolset").expect("toolset")["permissions"]["entries"]
                .as_array()
                .expect("a list")
                .len(),
            1
        );
    }

    #[test]
    fn a_grant_and_a_box_are_compared_with_one_spelling_of_a_path() {
        assert!(under("C:\\Work\\notes", &["c:/work".to_string()]));
        assert!(under("C:/work", &["C:/work/".to_string()]));
        assert!(!under("C:/workshop", &["C:/work".to_string()]));
        assert!(!under("", &["C:/work".to_string()]));
        assert!(!under("C:/work", &[]));
        // A grant with no entries has no path to refuse, so nothing is dropped.
        let (kept, dropped) = inside_ceiling(&json!({"root": "C:/elsewhere"}), &["C:/work".to_string()]);
        assert_eq!(kept, json!({"root": "C:/elsewhere"}));
        assert_eq!(dropped, 0);
        // A value that is not a grant is carried as it came; the port refused it
        // before this was asked.
        let (kept, dropped) = inside_ceiling(&json!("nonsense"), &[]);
        assert_eq!(kept, json!("nonsense"));
        assert_eq!(dropped, 0);
    }

    #[test]
    fn a_wire_the_ports_refuse_is_reported_and_produces_nothing() {
        // A toolbox with no recipe is what `silk_toolbox` refuses.
        let (outcome, statuses) = compute(PortValues::new().with("toolbox", json!({"roots": []})));
        let outputs = outcome.expect("a refused wire is not a failure");
        assert!(outputs.get("toolset").expect("toolset").is_null());
        assert!(statuses[0].starts_with("Invalid toolbox: needs \"recipe\""), "{statuses:?}");

        // The same for a grant the port refuses (D17: refused here, not later).
        let (outcome, statuses) = compute(
            PortValues::new()
                .with("toolbox", boxed())
                .with("permissions", json!({"entries": [{"mode": "read"}]})),
        );
        let outputs = outcome.expect("a refused grant is not a failure");
        assert!(outputs.get("permissions").expect("permissions").is_null());
        assert!(statuses[0].starts_with("Invalid permissions: needs a grant map"), "{statuses:?}");
    }

    #[test]
    fn one_tick_stands_for_the_same_command_of_every_toolchain() {
        let names = |list: &[&str]| list.iter().map(|name| name.to_string()).collect::<Vec<_>>();
        let available = names(&["cargo_test", "run_python", "run_python_2", "tool_2"]);
        assert_eq!(
            selected(&names(&["run_python", "tool"]), &available),
            ["run_python", "run_python_2"],
            "only a toolchain's command has a second one"
        );
    }

    #[test]
    fn a_tool_unticked_in_the_box_is_not_handed_on() {
        let mut toolbox = boxed();
        // `delete_file` was ticked once; "allow all" must not bring it back.
        assert_eq!(available(&toolbox), ["read_file", "ripgrep_search", "write_file"]);
        let (outcome, _) =
            compute(PortValues::new().with("toolbox", toolbox.clone()).with("allow_all", true));
        let outputs = outcome.expect("a toolset");
        assert_eq!(
            outputs.get("toolset").expect("toolset")["selection"],
            json!(["read_file", "ripgrep_search", "write_file"])
        );
        toolbox["selection"] = json!([]);
        assert!(available(&toolbox).is_empty(), "nothing ticked is nothing");
        toolbox.as_object_mut().expect("a map").remove("selection");
        assert_eq!(available(&toolbox).len(), 4);
        assert_eq!(available(&json!({})), Vec::<String>::new());
    }

    #[test]
    fn the_declaration_is_the_one_the_registry_publishes() {
        let declaration = ToolsetKernel::declaration();
        assert_eq!(declaration["kind"], "silk.toolset");
        assert!(
            declaration["meta"].get("supersedes").is_none(),
            "SilkToolSetNode: a v7 declaration aliases no V6 class"
        );
        assert_eq!(declaration["state"]["api"], 5);
    }
}
