// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! What an MCP server can reach, said out loud (G21, D84; Python
//! `mcp_reach.py`).
//!
//! Every file tool Silk registers is sandboxed: a root list, a
//! narrowing-only grant model, locks across agents. An MCP server is a
//! **separate process**: it writes wherever its own process can, Silk
//! neither sandboxes it nor sees it, and the `file_permissions` port on the
//! canvas says nothing about it. What Silk can do is stop the surface from
//! *implying* otherwise.
//!
//! Two things live here, and they answer different questions:
//!
//! * [`floor_for`] — the approval floor a tool gets from its annotations
//!   (`readOnlyHint` / `destructiveHint` / `openWorldHint`). This is what
//!   the approval gate asks about, so it decides who is interrupted.
//! * [`ReachReport`] — what a server looks like it can touch, for the node
//!   display, `mcp-check` and the log. It is a *report*: it never refuses a
//!   call. Refusing to mount a filesystem server would be Silk answering a
//!   question the user already answered by configuring it.
//!
//! Two honesty rules, because one of them is a heuristic over someone
//! else's names: **silence is not a promise** (a server whose tools do not
//! look filesystem-shaped may still write files), and the notice says
//! "look like", never "are the only ones".

use std::collections::BTreeMap;

use rmcp::model::ToolAnnotations;
use silk_core::Floor;

/// The verbs that suggest a tool *changes* something on a filesystem.
pub const WRITE_HINTS: [&str; 14] = [
    "write", "create", "delete", "remove", "move", "rename", "copy", "edit", "patch", "append", "mkdir",
    "save", "unlink", "chmod",
];

/// The verbs that suggest a tool *reads* a filesystem. Reported separately:
/// reading the user's disk from a process Silk does not sandbox is a smaller
/// thing than writing to it, but it is not nothing.
pub const READ_HINTS: [&str; 8] = ["read", "list", "glob", "search", "grep", "stat", "open", "cat"];

/// The words that make a hint filesystem-flavoured rather than generic. A
/// server full of `create_issue` / `list_repos` tools is not filesystem
/// access, and reporting it as such is how a notice trains people to ignore
/// notices.
const SUBJECTS: [&str; 15] = [
    "file",
    "files",
    "directory",
    "directories",
    "dir",
    "dirs",
    "folder",
    "folders",
    "path",
    "paths",
    "filesystem",
    "fs",
    "disk",
    "disks",
    "volume",
];

/// Endings stripped before matching, so "saves the file to disk" hits the
/// same `save` hint that `save_file` does. Servers write their descriptions
/// in prose and their names in verbs; both are evidence.
const ENDINGS: [&str; 5] = ["ing", "ies", "es", "ed", "s"];

/// The approval floor a tool's annotations earn it (D77, §13).
///
/// The order matters and is the whole rule:
///
/// 1. **No annotations, or no hint in them** → [`Floor::External`]. The
///    server told us nothing, so the tool is treated as reaching an open
///    world. A server cannot get a quiet approval by saying nothing.
/// 2. `openWorldHint == true` → [`Floor::External`], even when the tool
///    also claims `readOnlyHint`: a web search reads, and still leaves this
///    machine.
/// 3. `readOnlyHint == true` → [`Floor::ReadOnly`]: never interrupted.
/// 4. Anything else → [`Floor::Mutating`], with `destructiveHint == false`
///    meaning "additive only", which is still a change.
pub fn floor_for(annotations: Option<&ToolAnnotations>) -> Floor {
    let Some(annotations) = annotations else {
        return Floor::External;
    };
    if annotations.read_only_hint.is_none()
        && annotations.destructive_hint.is_none()
        && annotations.open_world_hint.is_none()
    {
        return Floor::External;
    }
    if annotations.open_world_hint == Some(true) {
        return Floor::External;
    }
    if annotations.read_only_hint == Some(true) {
        return Floor::ReadOnly;
    }
    Floor::Mutating
}

/// What a tool looks like it does to a filesystem.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum FileAccess {
    /// Nothing about it looks filesystem-shaped. Not a promise.
    #[default]
    None,
    Read,
    Write,
}

impl FileAccess {
    pub fn as_str(self) -> &'static str {
        match self {
            FileAccess::None => "",
            FileAccess::Read => "read",
            FileAccess::Write => "write",
        }
    }
}

/// One advertised tool, as the reach report sees it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolReach {
    /// The server's own name, not the namespaced one.
    pub name: String,
    pub floor: Floor,
    pub read_only: bool,
    pub destructive: bool,
    pub open_world: bool,
    pub file_access: FileAccess,
}

impl ToolReach {
    /// One line, as a person reads it in a status panel.
    pub fn line(&self) -> String {
        let mut flags = vec![match self.floor {
            Floor::ReadOnly => "read-only",
            Floor::Mutating => "mutating",
            Floor::External => "external",
            Floor::Process => "process",
            Floor::Load => "load",
        }];
        if self.destructive {
            flags.push("destructive");
        }
        if self.open_world {
            flags.push("open world");
        }
        if self.file_access != FileAccess::None {
            flags.push(match self.file_access {
                FileAccess::Write => "looks like file writes",
                FileAccess::Read => "looks like file reads",
                FileAccess::None => "",
            });
        }
        format!("{} — {}", self.name, flags.join(", "))
    }
}

/// Everything one server advertises, read as reach (Python's
/// `reach_notice` plus the per-tool floor).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReachReport {
    pub server: String,
    pub tools: Vec<ToolReach>,
}

impl ReachReport {
    /// Read a list of advertised tools.
    pub fn new(
        server: impl Into<String>,
        tools: impl IntoIterator<Item = (String, Option<ToolAnnotations>)>,
    ) -> Self {
        let tools = tools
            .into_iter()
            .map(|(name, annotations)| {
                let floor = floor_for(annotations.as_ref());
                ToolReach {
                    file_access: file_access(&name, annotations.as_ref()),
                    read_only: annotations.as_ref().and_then(|a| a.read_only_hint).unwrap_or(false),
                    destructive: annotations.as_ref().and_then(|a| a.destructive_hint).unwrap_or(false),
                    open_world: annotations.as_ref().and_then(|a| a.open_world_hint).unwrap_or(false),
                    floor,
                    name,
                }
            })
            .collect();
        ReachReport { server: server.into(), tools }
    }

    /// How many tools of each floor, so a node can say "3 external" without
    /// listing them.
    pub fn counts(&self) -> BTreeMap<Floor, usize> {
        let mut out = BTreeMap::new();
        for tool in &self.tools {
            *out.entry(tool.floor).or_insert(0) += 1;
        }
        out
    }

    /// The names of the tools that look like filesystem writes / reads.
    pub fn file_tools(&self) -> (Vec<String>, Vec<String>) {
        let mut writes = Vec::new();
        let mut reads = Vec::new();
        for tool in &self.tools {
            match tool.file_access {
                FileAccess::Write => writes.push(tool.name.clone()),
                FileAccess::Read => reads.push(tool.name.clone()),
                FileAccess::None => {}
            }
        }
        (writes, reads)
    }

    /// One sentence for the node's status line and the log, or `""`.
    ///
    /// Empty when nothing looks filesystem-shaped — which is *not* a
    /// guarantee that the server touches no files, and the sentence says so
    /// where it matters.
    pub fn notice(&self) -> String {
        let (writes, reads) = self.file_tools();
        if writes.is_empty() && reads.is_empty() {
            return String::new();
        }
        let mut parts = Vec::new();
        if !writes.is_empty() {
            parts.push(format!("writes ({})", writes.join(", ")));
        }
        if !reads.is_empty() {
            parts.push(format!("reads ({})", reads.join(", ")));
        }
        format!(
            "'{}' advertises tools that look like filesystem access: {}. An MCP server runs in its \
             own process, so Silk's file sandbox, grants and locks do not apply to it — what it may \
             touch is what its process may touch.",
            self.server,
            parts.join("; ")
        )
    }

    /// The whole report as lines: a count line, a line per tool, then the
    /// notice.
    pub fn lines(&self) -> Vec<String> {
        let mut out = Vec::new();
        let counts = self
            .counts()
            .into_iter()
            .map(|(floor, n)| format!("{n} {}", floor_name(floor)))
            .collect::<Vec<_>>();
        out.push(format!(
            "{}: {} tool(s){}",
            self.server,
            self.tools.len(),
            if counts.is_empty() { String::new() } else { format!(" ({})", counts.join(", ")) }
        ));
        for tool in &self.tools {
            out.push(format!("  {}", tool.line()));
        }
        let notice = self.notice();
        if !notice.is_empty() {
            out.push(format!("  ! {notice}"));
        }
        out
    }
}

fn floor_name(floor: Floor) -> &'static str {
    match floor {
        Floor::ReadOnly => "read-only",
        Floor::Mutating => "mutating",
        Floor::External => "external",
        Floor::Process => "process",
        Floor::Load => "load",
    }
}

/// Every plausible root of one word, not the single best guess.
///
/// "saves" is `save` after dropping `s` and `sav` after dropping `es`, and a
/// stemmer that had to choose would get one of them wrong. Nothing
/// downstream is harmed by an extra non-word: it only matches if it matches
/// a hint, and `sav` is not a hint.
fn stems(word: &str) -> Vec<String> {
    ENDINGS
        .iter()
        .filter(|e| word.len() > e.len() + 2 && word.ends_with(*e))
        .map(|e| word[..word.len() - e.len()].to_string())
        .collect()
}

fn words(name: &str, annotations: Option<&ToolAnnotations>) -> Vec<String> {
    let title = annotations.and_then(|a| a.title.as_deref()).unwrap_or("");
    let text = format!("{name} {title}").to_ascii_lowercase();
    let mut out: Vec<String> = text
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_string)
        .collect();
    let extra: Vec<String> = out.iter().flat_map(|w| stems(w)).collect();
    out.extend(extra);
    out
}

/// What one advertised tool looks like it does to a filesystem.
pub fn file_access(name: &str, annotations: Option<&ToolAnnotations>) -> FileAccess {
    let words = words(name, annotations);
    let has = |hints: &[&str]| words.iter().any(|w| hints.contains(&w.as_str()));
    if !has(&SUBJECTS) {
        return FileAccess::None;
    }
    if has(&WRITE_HINTS) {
        return FileAccess::Write;
    }
    if has(&READ_HINTS) {
        return FileAccess::Read;
    }
    FileAccess::None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn annotations(
        read_only: Option<bool>,
        destructive: Option<bool>,
        open: Option<bool>,
    ) -> ToolAnnotations {
        ToolAnnotations::from_raw(None, read_only, destructive, None, open)
    }

    #[test]
    fn no_annotations_is_the_floor_nobody_talks_themselves_out_of() {
        assert_eq!(floor_for(None), Floor::External);
        let empty = ToolAnnotations::default();
        assert_eq!(floor_for(Some(&empty)), Floor::External);
    }

    #[test]
    fn the_hints_map_to_the_three_floors() {
        // A closed-world read is the only thing that needs no approval.
        assert_eq!(floor_for(Some(&annotations(Some(true), None, Some(false)))), Floor::ReadOnly);
        // Read-only, but it leaves the machine: a web search.
        assert_eq!(floor_for(Some(&annotations(Some(true), None, Some(true)))), Floor::External);
        // Additive only, closed world: a change, and asked about.
        assert_eq!(floor_for(Some(&annotations(Some(false), Some(false), Some(false)))), Floor::Mutating);
        assert_eq!(floor_for(Some(&annotations(None, Some(true), Some(false)))), Floor::Mutating);
        // Open world wins over "it only writes a file".
        assert_eq!(floor_for(Some(&annotations(Some(false), Some(true), Some(true)))), Floor::External);
        // A read-only claim with no world hint is still closed-world.
        assert_eq!(floor_for(Some(&annotations(Some(true), None, None))), Floor::ReadOnly);
    }

    #[test]
    fn a_filesystem_tool_is_recognised_by_verb_and_subject() {
        assert_eq!(file_access("write_file", None), FileAccess::Write);
        assert_eq!(file_access("read_file", None), FileAccess::Read);
        // A stem, a plural and a prose verb all count.
        assert_eq!(file_access("saves the file to disk", None), FileAccess::Write);
        assert_eq!(file_access("list_files", None), FileAccess::Read);
        assert_eq!(file_access("glob_paths", None), FileAccess::Read);
        // Generic verbs without a filesystem subject do not.
        assert_eq!(file_access("create_issue", None), FileAccess::None);
        assert_eq!(file_access("list_repos", None), FileAccess::None);
        assert_eq!(file_access("rewrite_query", None), FileAccess::None);
        assert_eq!(file_access("search", None), FileAccess::None);
    }

    #[test]
    fn a_report_counts_floors_and_says_what_it_cannot_promise() {
        let report = ReachReport::new(
            "fs",
            [
                ("write_file".to_string(), Some(annotations(Some(false), Some(true), Some(false)))),
                ("read_file".to_string(), Some(annotations(Some(true), None, Some(false)))),
                ("fetch".to_string(), None),
            ],
        );
        assert_eq!(report.tools.len(), 3);
        let notice = report.notice();
        assert!(notice.contains("write_file"), "{notice}");
        assert!(notice.contains("read_file"), "{notice}");
        assert!(notice.contains("do not apply"), "{notice}");
        let (writes, reads) = report.file_tools();
        assert_eq!(writes, ["write_file"]);
        assert_eq!(reads, ["read_file"]);
        let lines = report.lines();
        assert!(lines[0].contains("3 tool(s)"), "{lines:?}");
        assert!(lines.iter().any(|l| l.contains("fetch — external")), "{lines:?}");
        // No floor is a promise of safety, and no filesystem-shaped tools
        // means no notice, not a clean bill of health.
        let quiet = ReachReport::new("api", [("create_issue".to_string(), None)]);
        assert_eq!(quiet.notice(), "");
    }

    #[test]
    fn a_server_that_says_nothing_is_external_all_the_way_down() {
        let report = ReachReport::new("silent", [("do_thing".to_string(), None)]);
        assert_eq!(report.counts().get(&Floor::External), Some(&1));
    }
}
