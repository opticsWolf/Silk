// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `ripgrep_search` (Python `ripgrep_tool.py`), on ripgrep's own crates.
//!
//! Python reached ripgrep through a wheel; here the walker (`ignore`) and
//! the searcher (`grep-searcher`, `grep-regex`) are linked in, so the
//! engine is always available. The walk prunes what the sandbox does not
//! show before it is opened, never follows a link, and respects
//! `.gitignore` the way `rg` does.

use std::path::Path;
use std::sync::Arc;

use grep_regex::{RegexMatcher, RegexMatcherBuilder};
use grep_searcher::{sinks::Lossy, BinaryDetection, Searcher, SearcherBuilder};
use ignore::overrides::OverrideBuilder;
use ignore::types::TypesBuilder;
use ignore::WalkBuilder;
use serde_json::{json, Map, Value as J};
use silk_core::{FnTool, Tool};
use silk_sandbox::{Access, Sandbox};

use crate::util::{self, boolean, integer, object, string, string_or_null, Args};

/// The three answers a search can give.
const MODES: [&str; 3] = ["content", "files_with_matches", "count"];

fn search(sb: &Sandbox, a: &Args) -> J {
    let pattern = util::s(a, "pattern", "");
    let path = util::s(a, "path", ".");
    let mode = util::s(a, "output_mode", "content");
    let max = util::i(a, "max_results", 200).max(1) as usize;
    let mut base = json!({
        "pattern": pattern, "path": path, "output_mode": mode, "matches": [], "files": [],
        "counts": {}, "total": 0, "truncated": false, "engine_available": true, "error": null,
    });
    match run_search(sb, a, &pattern, &path, &mode, max) {
        Ok((rel, hits)) => {
            base["path"] = json!(rel);
            hits.report(&mut base, &mode, max);
        }
        Err(e) => base["error"] = json!(e),
    }
    base
}

/// The search itself: the root, the matcher and the walk, then every file
/// the walk yields until the answer is full. The root's sandbox-relative
/// path and what was found, or the error the answer carries.
fn run_search(
    sb: &Sandbox,
    a: &Args,
    pattern: &str,
    path: &str,
    mode: &str,
    max: usize,
) -> Result<(String, Hits), String> {
    if !MODES.contains(&mode) {
        return Err(format!("output_mode must be 'content', 'files_with_matches' or 'count', not '{mode}'"));
    }
    let r = sb.resolve(path, Access::Read)?;
    if !r.path.exists() {
        return Err(format!("'{}' does not exist.", r.path.to_string_lossy().replace('\\', "/")));
    }
    let multiline = util::b(a, "multiline", false);
    let matcher = RegexMatcherBuilder::new()
        .case_insensitive(util::b(a, "ignore_case", false))
        .multi_line(multiline)
        .build(pattern)
        .map_err(search_error)?;
    let walk = walker(sb, &r.path, a)?;
    let mut searcher = SearcherBuilder::new()
        .line_number(true)
        .multi_line(multiline)
        .binary_detection(BinaryDetection::quit(b'\x00'))
        .build();
    let mut hits = Hits::default();
    for entry in walk.build().flatten() {
        if !entry.file_type().is_some_and(|t| t.is_file()) || !sb.mode_of(entry.path()).readable() {
            continue;
        }
        // Only a file that was searched and matched can fill the answer.
        if hits.search_file(sb, &mut searcher, &matcher, entry.path(), mode, max) && hits.full(mode, max) {
            break;
        }
    }
    Ok((r.rel, hits))
}

/// The error a bad pattern, glob or file type answers.
fn search_error(e: impl std::fmt::Display) -> String {
    format!("Invalid pattern or search error: {e}")
}

/// The walk: never through a link, pruned to what the sandbox shows, and
/// narrowed by the optional `glob` and `file_type`.
fn walker(sb: &Sandbox, root: &Path, a: &Args) -> Result<WalkBuilder, String> {
    let mut walk = WalkBuilder::new(root);
    walk.follow_links(false);
    if let Some(g) = util::opt_s(a, "glob") {
        let mut o = OverrideBuilder::new(root);
        o.add(&g).map_err(search_error)?;
        walk.overrides(o.build().map_err(search_error)?);
    }
    if let Some(t) = util::opt_s(a, "file_type") {
        let mut tb = TypesBuilder::new();
        tb.add_defaults();
        tb.select(&t);
        walk.types(tb.build().map_err(search_error)?);
    }
    let gate = sb.clone();
    walk.filter_entry(move |e| {
        let Some(ft) = e.file_type() else { return false };
        if ft.is_symlink() {
            return false;
        }
        if ft.is_dir() {
            gate.reachable(e.path())
        } else {
            gate.mode_of(e.path()).readable()
        }
    });
    Ok(walk)
}

/// What a search found so far, in each mode's shape.
#[derive(Default)]
struct Hits {
    matches: Vec<J>,
    files: Vec<String>,
    counts: Map<String, J>,
    total: usize,
}

impl Hits {
    /// Search one file, and record what it matched: whether it was searched
    /// and matched.
    fn search_file(
        &mut self,
        sb: &Sandbox,
        searcher: &mut Searcher,
        matcher: &RegexMatcher,
        path: &Path,
        mode: &str,
        max: usize,
    ) -> bool {
        // The handle check, as for any read: refuse a file with other names.
        let Ok(checked) = sb.resolve(&path.to_string_lossy(), Access::Read) else { return false };
        let Ok(file) = sb.open_read(&checked) else { return false };
        let rel = checked.rel;
        let mut n = 0usize;
        let room = max.saturating_sub(self.matches.len());
        let matches = &mut self.matches;
        let res = searcher.search_file(
            matcher,
            &file,
            Lossy(|lnum, line| {
                n += 1;
                match mode {
                    "content" => {
                        matches.push(json!({"file": rel, "line_number": lnum, "line": line.trim_end_matches(['\n', '\r'])}));
                        Ok(n < room)
                    }
                    "files_with_matches" => Ok(false),
                    _ => Ok(true),
                }
            }),
        );
        if res.is_err() || n == 0 {
            return false;
        }
        match mode {
            "files_with_matches" => self.files.push(rel),
            "count" => {
                self.counts.insert(rel, json!(n));
                self.total += n;
            }
            _ => {}
        }
        true
    }

    /// Whether the answer holds `max` results already.
    fn full(&self, mode: &str, max: usize) -> bool {
        (mode == "content" && self.matches.len() >= max)
            || (mode == "files_with_matches" && self.files.len() >= max)
    }

    /// Put what was found into the answer, in `mode`'s shape.
    fn report(self, base: &mut J, mode: &str, max: usize) {
        match mode {
            "files_with_matches" => {
                base["truncated"] = json!(self.files.len() >= max);
                base["total"] = json!(self.files.len());
                base["files"] = json!(self.files);
            }
            "count" => {
                base["counts"] = J::Object(self.counts);
                base["total"] = json!(self.total);
            }
            _ => {
                base["truncated"] = json!(self.matches.len() >= max);
                base["total"] = json!(self.matches.len());
                base["matches"] = json!(self.matches);
            }
        }
    }
}

pub fn ripgrep_search(sb: Arc<Sandbox>) -> Arc<dyn Tool> {
    FnTool::new(
        "ripgrep_search",
        "Fast recursive content search powered by ripgrep (in-process, .gitignore-aware). Choose output_mode: 'content' for matching lines, 'files_with_matches' for file paths, 'count' for per-file counts. Returns structured JSON.",
        object(
            &[
                ("pattern", string("Regular expression to search for (Rust regex syntax).")),
                ("path", json!({"type": "string", "default": ".", "description": "Directory or file to search (relative to sandbox root)."})),
                ("output_mode", json!({"type": "string", "enum": ["content", "files_with_matches", "count"], "default": "content", "description": "'content' = matching lines; 'files_with_matches' = just the file paths; 'count' = match count per file."})),
                ("glob", string_or_null("Optional glob to include/exclude files, e.g. '*.py' or '!*.test.js'.")),
                ("file_type", string_or_null("Optional ripgrep file type filter, e.g. 'py', 'rust', 'js'.")),
                ("ignore_case", boolean("Case-insensitive search.", false)),
                ("multiline", boolean("Allow matches to span multiple lines.", false)),
                ("max_results", integer("Maximum number of results (lines or files) to return.", 200, Some(1), None)),
            ],
            &["pattern"],
        ),
        move |a: Args, _| {
            let sb = sb.clone();
            async move { util::out(search(&sb, &a)) }
        },
    )
    .arc()
}
