// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.role` (§15.1 row 8): `SilkRoleNode`, form **C**.
//!
//! A persona and a hard tool selection, as one `silk_role`. The toolset on the
//! input is a **catalog**, not a grant: the tree lists its tools so a role can
//! narrow them further, and a role may only ever narrow — widening is not a thing
//! this port can say. Enforcement happens at dispatch inside the ToolBox, where a
//! denied call is refused with `role_denied`; what this node emits is the rule.
//!
//! ## The wire is the rule, not the role object
//!
//! Python returned a `Role` — a dataclass holding a `ToolSelector`, the built hook
//! callables and a `FileGrants`. §5.1 keeps callables and live objects off a wire,
//! so this kernel emits the same facts as data:
//!
//! | key | what it is |
//! |---|---|
//! | `id` / `name` | the role's id, Python's two spellings of one value |
//! | `instructions` | the persona text |
//! | `toolset` | the wired toolset, carried as it arrived |
//! | `selector` | `{"allow_names": […], "max_risk": …, "allow_all": …}`, and `"auto_pass"` when the role sets its own level |
//! | `max_rounds` | the loop bound |
//! | `hooks` | `{names, configs}`, without the ToolBox-only hooks |
//! | `file_grants` | the grant this role carries (the `<permissions>` output too) |
//!
//! `ports::validate("silk_role", …)` asks for `name` and `toolset`, which is why
//! both are always present: `name` is never blank (Python's `"role"` default) and
//! `toolset` is `null` rather than absent when nothing is wired.
//!
//! ## Three refusals Python made, kept
//!
//! * a wired `instructions` value that is not text is **ignored**, never read as
//!   instructions through its class name (Python logged and used `""`);
//! * a grant the port refuses grants **nothing** — it does not fall back to the
//!   wider upstream grant, because a fallback is a widening;
//! * `checked_tools` is filtered by what the wired toolset offers, so a role cannot
//!   allow a tool that was removed from the toolset above it.

use std::collections::BTreeSet;

use serde_json::{json, Value};
use silk_core::toolbox::{AutoPass, Floor, Risk};

use crate::kernel::{NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::ports;
use crate::registry::KindEntry;

use super::controls;
use super::mount;
use super::parse_declaration;
use super::toolbox;

/// The kind's declaration (`declarations/silk.role.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.role.json");

/// The id a role without one keeps (Python's `text_input(inputs, "role_id", "role")`).
pub const DEFAULT_ID: &str = "role";

/// The loop bound a role without one keeps.
pub const DEFAULT_MAX_ROUNDS: i64 = silk_core::DEFAULT_MAX_ROUNDS as i64;

/// The most rounds a role may ask for.
pub const MOST_ROUNDS: i64 = 1000;

/// The risks the `max_risk` row offers above "no ceiling" — narrowest first.
pub const RISKS: &[&str] = &["low", "medium", "high"];

/// The `auto_pass` choice that follows the ToolBox.
pub const AS_TOOLBOX: &str = "as_toolbox";

/// The Role node's status display has room for four lines.
const STATUS_LINES: usize = 4;
/// How many characters a status line aims for before wrapping to the next.
const STATUS_WIDTH: usize = 76;

/// The risk of a tool the role can name, when it is one we know. Tools this
/// node cannot identify (an MCP server's own tool) are left out rather than
/// guessed at.
fn risk_of_tool(name: &str, toolset: &Value) -> Option<Risk> {
    if let Some(risk) = silk_tools::risk_of(name) {
        return Some(risk);
    }
    match name {
        "okf_search" | "okf_read" => {
            let floor = match toolbox::knowledge_recipe(toolset) {
                Some(recipe) if recipe.approval_floor.eq_ignore_ascii_case("write") => Floor::Mutating,
                _ => Floor::ReadOnly,
            };
            Some(Risk::from_floor(floor))
        }
        "okf_ingest" => Some(Risk::from_floor(Floor::Mutating)),
        "list_workers" | "delegate" | "delegate_parallel" => Some(Risk::Low),
        _ => None,
    }
}

/// The chosen tools whose own risk is above *ceiling*, in chosen order.
fn tools_above(chosen: &[String], ceiling: Risk, toolset: &Value) -> Vec<String> {
    chosen
        .iter()
        .filter(|name| risk_of_tool(name, toolset).is_some_and(|risk| risk > ceiling))
        .cloned()
        .collect()
}

/// Wrap *names* under *header* into at most *max_lines* lines, naming as many
/// tools as fit and counting the rest. The Role node has four lines for its
/// whole status, so the caller reserves what the other facts need.
fn name_lines(header: &str, names: &[String], max_lines: usize) -> Vec<String> {
    let mut rows = vec![header.to_string()];
    let mut named = 0;
    for name in names {
        let row = rows.last_mut().expect("a row exists");
        let separator = if named == 0 { "" } else { ", " };
        if named == 0
            || row.chars().count() + separator.chars().count() + name.chars().count() <= STATUS_WIDTH
        {
            row.push_str(separator);
            row.push_str(name);
            named += 1;
        } else if rows.len() < max_lines {
            rows.push(format!("  {name}"));
            named += 1;
        } else {
            break;
        }
    }
    if let Some(remaining) = names.len().checked_sub(named).filter(|left| *left > 0) {
        let last = rows.last_mut().expect("a row exists");
        last.push_str(&format!(" (+{remaining} more)"));
    }
    rows
}

/// The Role node's status: what it chose, its ceiling, a warning for an
/// unknown saved value, and how many chosen tools are above the ceiling (with
/// names as far as the four lines allow).
pub fn status_line(
    chosen: &[String],
    ceiling: Option<Risk>,
    unknown: Option<&str>,
    toolset: &Value,
) -> String {
    let mut lines = Vec::new();
    let mut base = format!("{} chosen tool(s)", chosen.len());
    match ceiling {
        Some(risk) => base.push_str(&format!(" · risk ceiling: {risk}")),
        None => base.push_str(" · no risk ceiling"),
    }
    lines.push(base);
    if let Some(raw) = unknown {
        lines.push(format!("Saved risk ceiling '{raw}' is unknown; using low."));
    }
    if let Some(ceiling) = ceiling {
        let above = tools_above(chosen, ceiling, toolset);
        if !above.is_empty() {
            let max_lines = STATUS_LINES.saturating_sub(lines.len()).max(1);
            let header = format!("{} chosen tool(s) above the {ceiling} ceiling: ", above.len());
            lines.extend(name_lines(&header, &above, max_lines));
        }
    }
    lines.join("\n")
}

/// Hooks only a ToolBox can wire: they need its folder, its memory or its disk.
///
/// Python's `TOOLBOX_ONLY_HOOKS`, ported as data because it is data: a preset that
/// ticks one is told once here rather than left looking like it took effect.
pub const TOOLBOX_ONLY_HOOKS: &[&str] = &["spill", "remember", "run_log"];

/// `silk.role`'s registry entry.
pub const ENTRY: KindEntry = KindEntry { id: "silk.role", declaration: DECLARATION, make: new_kernel };

/// A new `silk.role` kernel: what [`KindEntry::make`] hands a node.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(RoleKernel)
}

/// The tools a wired toolset offers, or nothing.
pub fn toolset_tools(toolset: &Value) -> Vec<String> {
    let selection = toolbox::selection_of(toolset);
    if selection.is_empty() {
        // A toolset's `recipe` is the only other catalog it carries; a derivation
        // that narrowed nothing keeps the box's own list.
        toolbox::offered_of(toolset)
    } else {
        selection
    }
}

/// The hook selection with the ToolBox-only hooks taken out
/// (`_role_hook_settings`).
pub fn role_hooks(hooks: &toolbox::Hooks) -> toolbox::Hooks {
    toolbox::Hooks {
        names: hooks
            .names
            .iter()
            .filter(|name| !TOOLBOX_ONLY_HOOKS.contains(&name.as_str()))
            .cloned()
            .collect(),
        configs: hooks.configs.clone(),
    }
}

/// The hooks a preset ticked that this node cannot honour, sorted.
pub fn ignored_hooks(hooks: &toolbox::Hooks) -> Vec<String> {
    let ignored: BTreeSet<String> =
        hooks.names.iter().filter(|name| TOOLBOX_ONLY_HOOKS.contains(&name.as_str())).cloned().collect();
    ignored.into_iter().collect()
}

/// The role's `silk_role` value.
///
/// `ignored` is what a preset ticked that a role cannot honour: Python logged it,
/// and a wire has no log, so it rides in the descriptor where the person reading
/// the graph can see why a hook they ticked did nothing.
pub fn descriptor(spec: &RoleSpec<'_>) -> Value {
    let selector = &spec.selector;
    let mut value = json!({
        "id": spec.id,
        "name": spec.id,
        "instructions": spec.instructions,
        "toolset": spec.toolset,
        "selector": {
            "allow_names": selector.allow,
            "max_risk": selector.max_risk,
            "allow_all": selector.allow_all,
        },
        "max_rounds": spec.max_rounds,
        "hooks": spec.hooks.value(),
        "ignored_hooks": spec.ignored,
        "file_grants": spec.grants,
    });
    if let Some(level) = selector.auto_pass {
        value["selector"]["auto_pass"] = json!(level.as_str());
    }
    value
}

/// Everything a role descriptor is built from (see [`descriptor`]).
#[derive(Debug, Clone, Copy)]
pub struct RoleSpec<'a> {
    pub id: &'a str,
    pub instructions: &'a str,
    pub toolset: &'a Value,
    pub selector: Selector<'a>,
    pub max_rounds: i64,
    pub hooks: &'a toolbox::Hooks,
    pub grants: &'a Value,
    pub ignored: &'a [String],
}

/// Which of the toolset's tools a role may call.
#[derive(Debug, Clone, Copy)]
pub struct Selector<'a> {
    pub allow: &'a [String],
    pub max_risk: &'a str,
    /// The role's own level, or `None` to follow the ToolBox.
    pub auto_pass: Option<AutoPass>,
    pub allow_all: bool,
}

/// The kernel.
#[derive(Debug, Default)]
pub struct RoleKernel;

impl SilkKernel for RoleKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let toolset = inputs.get("toolset").cloned().unwrap_or(Value::Null);
        let available = toolset_tools(&toolset);
        let bundle = mount::mcp_of(&toolset);

        let id = {
            let read = controls::text(inputs, "role_id", DEFAULT_ID)?;
            let trimmed = read.trim();
            if trimmed.is_empty() {
                DEFAULT_ID.to_string()
            } else {
                trimmed.to_string()
            }
        };
        // A wired value that is not text is ignored rather than read as text: a
        // list's repr must never become a persona (Python's `except ValueError`).
        let instructions = inputs.text("instructions").unwrap_or_default();

        // A grant the port refuses grants nothing: never a fallback to the wider
        // upstream grant (D17).
        let grant = inputs.get("permissions").cloned().unwrap_or(Value::Null);
        let grants = match ports::validate("file_permissions", &grant) {
            Ok(()) => grant,
            Err(_refused) => Value::Object(serde_json::Map::new()),
        };

        let hooks = toolbox::hooks(inputs);
        let ignored = ignored_hooks(&hooks);
        let hooks = role_hooks(&hooks);

        let checked = toolbox::names(inputs, "checked_tools");
        let allow = mount::select_ticks(&checked, &available, &bundle);
        let raw_risk = controls::text_trimmed(inputs, "max_risk", "")?;
        let unknown_risk =
            (!raw_risk.is_empty() && raw_risk != "no_ceiling" && Risk::parse(&raw_risk).is_none())
                .then_some(raw_risk.as_str());
        let max_risk = Risk::ceiling(&raw_risk);
        let max_risk_text = max_risk.map(Risk::as_str).unwrap_or("").to_string();
        let auto_pass = match controls::text_trimmed(inputs, "auto_pass", AS_TOOLBOX)?.as_str() {
            "" | AS_TOOLBOX => None,
            level => Some(AutoPass::parse(level)),
        };
        let allow_all = controls::flag(inputs, "allow_all", false)?;
        let max_rounds = controls::int(inputs, "max_rounds", DEFAULT_MAX_ROUNDS)?.clamp(1, MOST_ROUNDS);

        let chosen: Vec<String> = if allow_all { available.clone() } else { allow.clone() };
        // The MCP note goes on the first line, so the status keeps its height.
        let allowed = if allow_all { vec![mount::MCP_STAR.to_string()] } else { allow.clone() };
        let status = status_line(&chosen, max_risk, unknown_risk, &toolset);
        let (first, rest) = status.split_once('\n').unwrap_or((status.as_str(), ""));
        let first =
            mount::append_blocked_note(first.to_string(), &mount::live_mcp_names_now(cx, &bundle), &allowed);
        cx.display("status", json!(if rest.is_empty() { first } else { format!("{first}\n{rest}") }));
        let role = descriptor(&RoleSpec {
            id: &id,
            instructions: &instructions,
            toolset: &toolset,
            selector: Selector { allow: &allow, max_risk: &max_risk_text, auto_pass, allow_all },
            max_rounds,
            hooks: &hooks,
            grants: &grants,
            ignored: &ignored,
        });
        Ok(Outputs::new().with("role", role).with("permissions", grants))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sinks::RecordingSink;

    fn toolset() -> Value {
        json!({
            "recipe": [{"source": "tool_selection", "keep": ["read_file"], "offered": ["read_file"]}],
            "selection": ["read_file", "ripgrep_search"],
            "offered": ["read_file", "ripgrep_search", "write_file"],
            "knowledge": {"level": "write", "from": "write"},
            "permissions": null,
        })
    }

    fn compute(inputs: PortValues) -> (Outputs, RecordingSink) {
        let mut sink = RecordingSink::new();
        let outputs = {
            let mut cx = SilkCx::detached("uid-role", &mut sink);
            RoleKernel.compute(&inputs, &mut cx).expect("a role describes itself")
        };
        (outputs, sink)
    }

    #[test]
    fn a_wired_toolset_and_a_selection_are_one_role() {
        let inputs = PortValues::new()
            .with("toolset", toolset())
            .with("role_id", " researcher ")
            .with("instructions", "# Be careful")
            .with("checked_tools", json!(["read_file", "write_file"]))
            .with("max_risk", "medium")
            .with("max_rounds", 8)
            .with("hooks_config", json!({"names": ["timing", "spill"], "configs": {"timing": {"ms": 5}}}));
        let (outputs, _sink) = compute(inputs);
        let role = outputs.get("role").expect("role");
        assert_eq!(role["id"], "researcher");
        assert_eq!(role["name"], "researcher");
        assert_eq!(role["instructions"], "# Be careful");
        assert_eq!(role["toolset"]["selection"], json!(["read_file", "ripgrep_search"]));
        assert_eq!(role["selector"]["allow_names"], json!(["read_file"]));
        assert_eq!(role["selector"]["max_risk"], "medium");
        assert_eq!(role["selector"]["allow_all"], false);
        assert_eq!(role["max_rounds"], 8);
        assert_eq!(role["hooks"]["names"], json!(["timing"]), "spill is a ToolBox's to wire");
        ports::validate("silk_role", role).expect("a silk_role");
    }

    #[test]
    fn a_role_with_nothing_wired_still_names_itself_and_carries_a_toolset_key() {
        let (outputs, _sink) = compute(PortValues::new());
        let role = outputs.get("role").expect("role");
        assert_eq!(role["id"], "role");
        assert_eq!(role["name"], "role");
        assert!(role["toolset"].is_null());
        assert_eq!(role["selector"]["allow_names"], json!([]));
        assert_eq!(role["max_rounds"], 100);
        ports::validate("silk_role", role).expect("a silk_role");
        // An empty `role_id` is the default, not an empty name the port refuses.
        let (outputs, _sink) = compute(PortValues::new().with("role_id", "   "));
        assert_eq!(outputs.get("role").expect("role")["name"], "role");
    }

    #[test]
    fn a_role_can_only_narrow_what_the_toolset_offers() {
        let (outputs, _sink) = compute(
            PortValues::new()
                .with("toolset", toolset())
                .with("checked_tools", json!(["write_file", "gone_tool"])),
        );
        let role = outputs.get("role").expect("role");
        assert_eq!(
            role["selector"]["allow_names"],
            json!([]),
            "write_file is offered by the box but not by the toolset, so it is not this role's to allow"
        );
    }

    #[test]
    fn an_unknown_saved_risk_fails_closed_to_low_and_says_so() {
        let (outputs, sink) = compute(
            PortValues::new()
                .with("toolset", toolset())
                .with("allow_all", true)
                .with("max_risk", "almost-certainly"),
        );
        let role = outputs.get("role").expect("role");
        assert_eq!(role["selector"]["allow_all"], true);
        assert_eq!(role["selector"]["max_risk"], "low", "an unknown ceiling is low, never no ceiling");
        assert_eq!(role["selector"]["allow_names"], json!([]));
        let status = sink.last_display("status").and_then(Value::as_str).unwrap_or_default();
        assert!(status.contains("almost-certainly") && status.contains("unknown"), "{status}");
        assert!(status.contains("using low"), "{status}");
    }

    #[test]
    fn the_status_names_chosen_tools_above_the_ceiling_within_four_lines() {
        let above = json!([
            "write_file",
            "edit_file",
            "delete_file",
            "web_search",
            "web_download",
            "code_commit",
            "cargo_test",
            "git_push"
        ]);
        let box_tools = json!([
            "read_file",
            "write_file",
            "edit_file",
            "delete_file",
            "web_search",
            "web_download",
            "code_commit",
            "cargo_test",
            "git_push"
        ]);
        let (outputs, sink) = compute(
            PortValues::new()
                .with("toolset", json!({"offered": box_tools, "recipe": [{"source": "tool_selection", "keep": box_tools}]}))
                .with("checked_tools", above)
                .with("max_risk", "low"),
        );
        let status = sink.last_display("status").and_then(Value::as_str).unwrap_or_default();
        assert!(status.lines().count() <= 4, "{status}");
        assert!(status.contains("chosen tool(s) above the low ceiling"), "{status}");
        assert!(status.contains("write_file"), "{status}");
        assert!(status.contains("git_push"), "{status}");
        assert!(!status.contains("code_commit"), "a low commit is below a low ceiling: {status}");
        assert_eq!(outputs.get("role").expect("role")["selector"]["max_risk"], "low");
    }

    #[test]
    fn a_low_ceiling_keeps_commit_and_rejects_push_and_writes() {
        let tools = json!([
            "read_file",
            "write_file",
            "code_commit",
            "code_branch_create",
            "cargo_fmt",
            "cargo_test",
            "git_fetch",
            "git_push",
            "mypy_check",
            "run_python"
        ]);
        let (outputs, sink) = compute(
            PortValues::new()
                .with(
                    "toolset",
                    json!({"offered": tools, "recipe": [{"source": "tool_selection", "keep": tools}]}),
                )
                .with("checked_tools", tools)
                .with("max_risk", "low"),
        );
        let status = sink.last_display("status").and_then(Value::as_str).unwrap_or_default();
        assert!(status.contains("chosen tool(s) above the low ceiling"), "{status}");
        for name in ["write_file", "cargo_test", "git_fetch", "git_push", "run_python"] {
            assert!(status.contains(name), "{name} should be above the ceiling: {status}");
        }
        for name in ["code_commit", "code_branch_create", "cargo_fmt", "mypy_check"] {
            assert!(!status.contains(name), "{name} is low and should not be named: {status}");
        }
        assert_eq!(outputs.get("role").expect("role")["selector"]["max_risk"], "low");
    }

    #[test]
    fn a_role_follows_the_toolbox_until_it_sets_its_own_level() {
        let level = |inputs: PortValues| {
            let (outputs, _sink) = compute(inputs.with("toolset", toolset()));
            crate::kinds::agent::role_spec(outputs.get("role")).auto_pass
        };
        assert_eq!(level(PortValues::new()), None);
        assert_eq!(level(PortValues::new().with("auto_pass", "as_toolbox")), None);
        for (saved, expected) in
            [("nothing", AutoPass::Nothing), ("low", AutoPass::Low), ("medium", AutoPass::Medium)]
        {
            assert_eq!(level(PortValues::new().with("auto_pass", saved)), Some(expected), "{saved}");
        }
        assert_eq!(level(PortValues::new().with("auto_pass", "high")), Some(AutoPass::Nothing));
    }

    #[test]
    fn the_no_ceiling_token_is_an_empty_risk() {
        let (outputs, _sink) = compute(PortValues::new().with("max_risk", "no_ceiling"));
        assert_eq!(outputs.get("role").expect("role")["selector"]["max_risk"], "");
        let (outputs, _sink) = compute(PortValues::new().with("max_risk", "high"));
        assert_eq!(outputs.get("role").expect("role")["selector"]["max_risk"], "high");
    }

    #[test]
    fn instructions_that_are_not_text_are_ignored_rather_than_rendered() {
        let (outputs, _sink) = compute(PortValues::new().with("instructions", json!({"a": 1})));
        assert_eq!(outputs.get("role").expect("role")["instructions"], "");
        // Text is trimmed, as Python's `text_input` trimmed it.
        let (outputs, _sink) = compute(PortValues::new().with("instructions", "  hi  "));
        assert_eq!(outputs.get("role").expect("role")["instructions"], "hi");
    }

    #[test]
    fn an_invalid_grant_grants_nothing_and_never_widens() {
        let (outputs, _sink) =
            compute(PortValues::new().with("permissions", json!({"entries": [{"mode": "read"}]})));
        assert_eq!(outputs.get("permissions"), Some(&json!({})));
        assert_eq!(outputs.get("role").expect("role")["file_grants"], json!({}));
        // A grant the port accepts is carried to both outputs.
        let grant = json!({"root": "C:/work", "entries": [{"path": "C:/work/a", "mode": "read"}]});
        let (outputs, _sink) = compute(PortValues::new().with("permissions", grant.clone()));
        assert_eq!(outputs.get("permissions"), Some(&grant));
        assert_eq!(outputs.get("role").expect("role")["file_grants"], grant);
    }

    #[test]
    fn the_toolbox_only_hooks_are_reported_and_dropped() {
        let hooks = toolbox::Hooks::read(Some(
            &json!({"names": ["spill", "timing", "remember", "run_log"], "configs": {}}),
        ));
        assert_eq!(ignored_hooks(&hooks), ["remember", "run_log", "spill"]);
        assert_eq!(role_hooks(&hooks).names, ["timing"]);
        // A role with nothing ticked ignores nothing and carries nothing.
        assert!(ignored_hooks(&toolbox::Hooks::default()).is_empty());
        assert!(role_hooks(&toolbox::Hooks::default()).is_empty());
    }

    #[test]
    fn a_max_rounds_outside_the_rows_range_is_kept_inside_it() {
        let (outputs, _sink) = compute(PortValues::new().with("max_rounds", 5000));
        assert_eq!(outputs.get("role").expect("role")["max_rounds"], 1000);
        let (outputs, _sink) = compute(PortValues::new().with("max_rounds", 0));
        assert_eq!(outputs.get("role").expect("role")["max_rounds"], 1);
    }

    #[test]
    fn a_toolsets_own_catalog_is_its_selection_and_then_its_offered_list() {
        assert_eq!(toolset_tools(&toolset()), ["read_file", "ripgrep_search"]);
        let mut narrowed = toolset();
        narrowed["selection"] = json!([]);
        assert_eq!(
            toolset_tools(&narrowed),
            ["read_file", "ripgrep_search", "write_file"],
            "a derivation that narrowed nothing keeps the box's list"
        );
        assert!(toolset_tools(&Value::Null).is_empty());
    }

    #[test]
    fn the_declaration_is_the_one_the_registry_publishes() {
        let declaration = RoleKernel::declaration();
        assert_eq!(declaration["kind"], "silk.role");
        assert!(
            declaration["meta"].get("supersedes").is_none(),
            "SilkRoleNode: a v7 declaration aliases no V6 class"
        );
        assert_eq!(declaration["state"]["api"], 4);
    }
}
