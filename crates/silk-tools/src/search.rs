// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `ripgrep_search` (Python `ripgrep_tool.py`), on ripgrep's own crates.
//!
//! Python reached ripgrep through a wheel; here the walker (`ignore`) and
//! the searcher (`grep-searcher`, `grep-regex`) are linked in, so the
//! engine is always available. The walk prunes what the sandbox does not
//! show before it is opened, never follows a link, and respects
//! `.gitignore` the way `rg` does.

use std::sync::Arc;

use grep_regex::RegexMatcherBuilder;
use grep_searcher::{sinks::Lossy, BinaryDetection, SearcherBuilder};
use ignore::overrides::OverrideBuilder;
use ignore::types::TypesBuilder;
use ignore::WalkBuilder;
use serde_json::{json, Map, Value as J};
use silk_core::{FnTool, Tool};
use silk_sandbox::{Access, Sandbox};

use crate::util::{self, boolean, integer, object, string, string_or_null, Args};

fn search(sb: &Sandbox, a: &Args) -> J {
    let pattern = util::s(a, "pattern", "");
    let path = util::s(a, "path", ".");
    let mode = util::s(a, "output_mode", "content");
    let max = util::i(a, "max_results", 200).max(1) as usize;
    let mut base = json!({
        "pattern": pattern, "path": path, "output_mode": mode, "matches": [], "files": [],
        "counts": {}, "total": 0, "truncated": false, "engine_available": true, "error": null,
    });
    let fail = |mut b: J, e: String| {
        b["error"] = json!(e);
        b
    };
    if !matches!(mode.as_str(), "content" | "files_with_matches" | "count") {
        return fail(
            base,
            format!("output_mode must be 'content', 'files_with_matches' or 'count', not '{mode}'"),
        );
    }
    let r = match sb.resolve(&path, Access::Read) {
        Ok(r) => r,
        Err(e) => return fail(base, e),
    };
    if !r.path.exists() {
        return fail(base, format!("'{}' does not exist.", r.path.to_string_lossy().replace('\\', "/")));
    }
    let multiline = util::b(a, "multiline", false);
    let matcher = match RegexMatcherBuilder::new()
        .case_insensitive(util::b(a, "ignore_case", false))
        .multi_line(multiline)
        .build(&pattern)
    {
        Ok(m) => m,
        Err(e) => return fail(base, format!("Invalid pattern or search error: {e}")),
    };
    let mut walk = WalkBuilder::new(&r.path);
    walk.follow_links(false);
    if let Some(g) = util::opt_s(a, "glob") {
        let mut o = OverrideBuilder::new(&r.path);
        if let Err(e) = o.add(&g) {
            return fail(base, format!("Invalid pattern or search error: {e}"));
        }
        match o.build() {
            Ok(o) => {
                walk.overrides(o);
            }
            Err(e) => return fail(base, format!("Invalid pattern or search error: {e}")),
        }
    }
    if let Some(t) = util::opt_s(a, "file_type") {
        let mut tb = TypesBuilder::new();
        tb.add_defaults();
        tb.select(&t);
        match tb.build() {
            Ok(types) => {
                walk.types(types);
            }
            Err(e) => return fail(base, format!("Invalid pattern or search error: {e}")),
        }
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
    let mut searcher = SearcherBuilder::new()
        .line_number(true)
        .multi_line(multiline)
        .binary_detection(BinaryDetection::quit(b'\x00'))
        .build();
    let mut matches: Vec<J> = Vec::new();
    let mut files: Vec<String> = Vec::new();
    let mut counts = Map::new();
    let mut total = 0usize;
    for entry in walk.build().flatten() {
        if !entry.file_type().is_some_and(|t| t.is_file()) || !sb.mode_of(entry.path()).readable() {
            continue;
        }
        // The handle check, as for any read: refuse a file with other names.
        let Ok(checked) = sb.resolve(&entry.path().to_string_lossy(), Access::Read) else { continue };
        let Ok(file) = sb.open_read(&checked) else { continue };
        let rel = checked.rel.clone();
        let mut n = 0usize;
        let room = max.saturating_sub(matches.len());
        let res = searcher.search_file(
            &matcher,
            &file,
            Lossy(|lnum, line| {
                n += 1;
                match mode.as_str() {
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
            continue;
        }
        match mode.as_str() {
            "files_with_matches" => files.push(rel),
            "count" => {
                counts.insert(rel, json!(n));
                total += n;
            }
            _ => {}
        }
        if (mode == "content" && matches.len() >= max) || (mode == "files_with_matches" && files.len() >= max)
        {
            break;
        }
    }
    base["path"] = json!(r.rel);
    match mode.as_str() {
        "files_with_matches" => {
            base["truncated"] = json!(files.len() >= max);
            base["total"] = json!(files.len());
            base["files"] = json!(files);
        }
        "count" => {
            base["counts"] = J::Object(counts);
            base["total"] = json!(total);
        }
        _ => {
            base["truncated"] = json!(matches.len() >= max);
            base["total"] = json!(matches.len());
            base["matches"] = json!(matches);
        }
    }
    base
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
