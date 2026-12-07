// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.memory` (§20, M-S10): form **D** — a declaration and a kernel.
//!
//! What an agent learns outlives the run that learned it: one namespace is one
//! file, a write appends to it, and a read comes back with what earlier runs
//! (and other processes) put there. That is the whole node, and the reason it is
//! a node rather than a field on `silk.agent`: a memory two agents share is a
//! wire between them, and a memory nobody shares is a wire into one.
//!
//! ## Why append-only JSON Lines, and not a `macrame` ledger
//!
//! `silk-ledger` is this workspace's durable store, and this node does use it —
//! its files are written the way [`silk_ledger::cost`] writes its own
//! (append-only JSONL, one record per line, the timestamps from
//! [`silk_ledger::store::now_iso`]), so a person can read a memory with `cat` and
//! a broken line costs one entry rather than the file. What it is *not* is a
//! `LedgerRegistry` file: [`LedgerKind`](silk_ledger::LedgerKind) names exactly
//! the three ledgers `silk-ledger` owns (`tasks`, `history`, `transcript`), a
//! memory is none of them, and stamping `silk.ledger.kind: history` onto a memory
//! file so a generic reader would open it is the kind of lie that surfaces as a
//! corrupt history a year later. A fourth kind is `silk-ledger`'s decision to
//! make, not a node's — and it would bring `macrame-db`, a database engine, to a
//! node whose whole state is lines of text. No new dependency is involved either
//! way: `rusqlite` stays out of this workspace exactly as it is.
//!
//! ## What a memory *is*
//!
//! One line per entry: `{"key", "text", "tags", "at"}`. An entry's key is the one
//! it was given, or the slug of its own text when it was given none, so a person
//! reading the file can tell two remembered sentences apart. Reading folds the
//! file **by key, last write winning**: remembering the same thing twice is one
//! memory, and a correction replaces what it corrects without a rewrite.
//!
//! `max_entries` is a ceiling on the folded memory, not on the file: a write that
//! pushes past it rewrites the file without the oldest distinct keys, so a memory
//! left running for months stays a file a person can open. The rewrite is
//! atomic-ish (write beside, then rename) because the alternative is a crash
//! halfway through a memory that was fine a moment ago.
//!
//! ## The three tools, and what they are worth
//!
//! `memory_read`, `memory_write` and `memory_search` are emitted as a `toolset`
//! recipe entry, the same wire [`super::toolset`] narrows and [`super::toolbox`]
//! replays. They are *offers*: this node states which calls the memory supports
//! and over which file, and a toolbox decides what a run may reach. Nothing here
//! offers a tool that writes outside its own namespace file.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde_json::{json, Map, Value};

use crate::kernel::{kind_of, NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::registry::KindEntry;

use super::controls;
use super::file_path;
use super::parse_declaration;

/// The kind's declaration (`declarations/silk.memory.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.memory.json");

/// The namespace a node remembers in when nobody named one.
pub const DEFAULT_NAMESPACE: &str = "default";

/// How many entries the file keeps when nobody said otherwise.
pub const DEFAULT_MAX_ENTRIES: i64 = 1000;

/// How many entries a recall returns when it has no query: the newest ones,
/// which is what makes a fresh evaluation read the memory without asking for
/// anything.
pub const RECALL_LIMIT: usize = 8;

/// The directory under the runtime's root a memory lives in by default.
pub const MEMORY_DIR: &str = "memory";

/// The three tools the emitted toolset offers, in the order it offers them.
pub const TOOL_READ: &str = "memory_read";
pub const TOOL_WRITE: &str = "memory_write";
pub const TOOL_SEARCH: &str = "memory_search";
pub const TOOLS: [&str; 3] = [TOOL_READ, TOOL_WRITE, TOOL_SEARCH];

/// `silk.memory`'s registry entry.
pub const ENTRY: KindEntry = KindEntry { id: "silk.memory", declaration: DECLARATION, make: new_kernel };

/// A new `silk.memory` kernel: what [`KindEntry::make`] hands a node.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(MemoryKernel)
}

/// The `silk.memory` kernel.
///
/// Stateless on purpose: the file is the state, so a saved graph reopened on
/// another machine reads whatever that machine remembers, and a kernel that kept
/// a cache would be a second answer to the same question.
#[derive(Debug, Default)]
pub struct MemoryKernel;

impl SilkKernel for MemoryKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let namespace = {
            let asked = controls::text_trimmed(inputs, "namespace", DEFAULT_NAMESPACE)?;
            if asked.is_empty() {
                DEFAULT_NAMESPACE.to_string()
            } else {
                asked
            }
        };
        let max_entries = controls::int(inputs, "max_entries", DEFAULT_MAX_ENTRIES)?.max(1) as usize;
        let path =
            memory_path(inputs, cx.runtime().map(|runtime| runtime.config.root.as_path()), &namespace)?;

        let wanted = entries_from(inputs.get("write_entries"))?;
        let mut total = read_all(&path)?;
        let written = wanted.len();
        if !wanted.is_empty() {
            for entry in wanted {
                total.push(entry);
            }
            write_all(&path, &total, max_entries)?;
            total = read_all(&path)?;
        }

        let remembered = fold(total);
        let query = controls::text_trimmed(inputs, "query", "")?;
        let held = remembered.len();
        let matched = recall(&remembered, &query, RECALL_LIMIT);
        let shown = matched.len();
        let context = context_text(&matched);
        let listing: Vec<Value> = matched.iter().map(|entry| entry.to_value()).collect();

        cx.display("status", json!(status(written, shown, held, &namespace)));
        Ok(Outputs::new()
            .with("memories", Value::Array(listing))
            .with("context_text", context)
            .with("toolset", toolset(&path, &namespace)))
    }
}

/// One remembered thing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    /// What the entry is filed under: given, or the slug of its text.
    pub key: String,
    /// The remembered text.
    pub text: String,
    /// Tags, for a search to match on.
    pub tags: Vec<String>,
    /// When it was written, as `silk-ledger` stamps its own records.
    pub at: String,
}

impl Entry {
    /// A new entry, stamped now.
    pub fn new(key: impl Into<String>, text: impl Into<String>, tags: Vec<String>) -> Entry {
        Entry { key: key.into(), text: text.into(), tags, at: silk_ledger::store::now_iso() }
    }

    /// The line this entry is written as.
    pub fn to_value(&self) -> Value {
        json!({"key": self.key, "text": self.text, "tags": self.tags, "at": self.at})
    }

    /// The entry a line holds, or `None` when the line is not one.
    ///
    /// A line this does not understand is skipped by the reader rather than
    /// failing the node: a file a person edited by hand is still their memory,
    /// and one bad line is one entry lost, not the whole namespace.
    pub fn from_value(value: &Value) -> Option<Entry> {
        let map = value.as_object()?;
        let text = text_of(map)?;
        let key = map.get("key").and_then(Value::as_str).map(str::to_string).unwrap_or_else(|| slug(&text));
        let tags = strings(map.get("tags"));
        let at = map.get("at").and_then(Value::as_str).unwrap_or_default().to_string();
        Some(Entry { key, text, tags, at })
    }

    /// Everything a search looks at, folded to one lowercased string.
    fn haystack(&self) -> String {
        format!("{} {} {}", self.key, self.text, self.tags.join(" ")).to_lowercase()
    }
}

/// The file one namespace lives in.
///
/// Three rules, in this order: the path the node was given; else
/// `<runtime root>/memory/<namespace>.jsonl`; else nothing, because a context
/// without a runtime has no root to default to and inventing one would put a
/// memory in the process's working directory.
pub fn memory_path(
    inputs: &PortValues,
    runtime_root: Option<&Path>,
    namespace: &str,
) -> Result<PathBuf, NodeError> {
    let asked = controls::text_trimmed(inputs, "db_path", "")?;
    if !asked.is_empty() {
        let path = file_path::absolute(&file_path::expand_home(&asked));
        return Ok(file_stem_as_namespace(path, namespace));
    }
    let Some(root) = runtime_root else {
        return Err(NodeError::new(
            "this memory needs a db_path: it was computed without Silk's runtime, so there is no \
             root to keep it under",
        ));
    };
    Ok(root.join(MEMORY_DIR).join(format!("{}.jsonl", slug(namespace))))
}

/// A path that names a file is used as it is; one that names a folder gets the
/// namespace's file name, because a person picking a folder means "keep it here".
fn file_stem_as_namespace(path: PathBuf, namespace: &str) -> PathBuf {
    let folder = path.extension().is_none() && !path.as_os_str().to_string_lossy().ends_with(".jsonl");
    let named = file_path::file_name(&path);
    if folder || named.is_empty() || named == "." || named == ".." {
        path.join(format!("{}.jsonl", slug(namespace)))
    } else {
        path
    }
}

/// The entries the `write_entries` port carries, in the order they arrived.
///
/// One entry or a list of them: a single map is what a hand-built wire carries
/// when a node remembers one thing, and a single string is what a prompt hands
/// over when an agent answers. A map with neither text nor key has nothing to
/// remember and names itself, because silently remembering an empty line is how
/// a memory fills with blanks.
pub fn entries_from(value: Option<&Value>) -> Result<Vec<Entry>, NodeError> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    match value {
        Value::Null => Ok(Vec::new()),
        Value::String(text) => {
            Ok(if text.trim().is_empty() { Vec::new() } else { vec![remembered(text, &[])] })
        }
        Value::Array(items) => {
            let mut entries = Vec::with_capacity(items.len());
            for (index, item) in items.iter().enumerate() {
                match item {
                    Value::String(text) if text.trim().is_empty() => {}
                    Value::String(text) => entries.push(remembered(text, &[])),
                    Value::Object(map) => entries.push(from_map(map, index)?),
                    other => {
                        return Err(NodeError::new(format!(
                            "write_entries[{index}] needs text or a map, got {}",
                            kind_of(other)
                        )));
                    }
                }
            }
            Ok(entries)
        }
        Value::Object(map) => Ok(vec![from_map(map, 0)?]),
        other => Err(NodeError::new(format!(
            "'write_entries' needs text, a map or a list, got {}",
            kind_of(other)
        ))),
    }
}

/// One map item, with the index it sat at in the error it raises.
fn from_map(map: &Map<String, Value>, index: usize) -> Result<Entry, NodeError> {
    let text = text_of(map).ok_or_else(|| {
        NodeError::new(format!(
            "write_entries[{index}] needs \"text\" (or \"content\"/\"value\") to remember"
        ))
    })?;
    let key = ["key", "id", "name"]
        .iter()
        .find_map(|field| map.get(*field).and_then(Value::as_str))
        .map(str::to_string)
        .unwrap_or_else(|| slug(&text));
    Ok(Entry::new(key, text, strings(map.get("tags"))))
}

/// The text of a map, whichever of the three field names carried it.
fn text_of(map: &Map<String, Value>) -> Option<String> {
    ["text", "content", "value"]
        .iter()
        .find_map(|field| map.get(*field).and_then(Value::as_str))
        .map(str::to_string)
        .filter(|text| !text.trim().is_empty())
}

/// A string as its own entry, keyed by its slug.
fn remembered(text: &str, tags: &[String]) -> Entry {
    Entry::new(slug(text), text, tags.to_vec())
}

/// *value* as a list of strings: a list, or one comma-separated string.
fn strings(value: Option<&Value>) -> Vec<String> {
    match value {
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(Value::as_str)
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .map(str::to_string)
            .collect(),
        Some(Value::String(text)) => {
            text.split(',').map(str::trim).filter(|t| !t.is_empty()).map(str::to_string).collect()
        }
        _ => Vec::new(),
    }
}

/// A short, readable form of *text*, for a key nobody gave.
///
/// Not a hash: the point of a key is that a person reading the file knows what
/// the entry is about, and 48 characters of the entry itself does that better
/// than twelve hex digits. Two entries that open the same way share a key, and
/// therefore collapse under [`fold`] — which is what remembering the same
/// sentence twice should do.
pub fn slug(text: &str) -> String {
    let cleaned: String =
        text.trim().chars().map(|c| if c.is_alphanumeric() { c.to_ascii_lowercase() } else { ' ' }).collect();
    let joined = cleaned.split_whitespace().collect::<Vec<&str>>().join("-");
    let short: String = joined.chars().take(48).collect();
    if short.is_empty() {
        "memory".to_string()
    } else {
        short
    }
}

/// Every entry the file holds, in the order it was written.
///
/// A missing file is an empty memory, not an error: the first evaluation of a
/// fresh graph writes the first line. A line that is not JSON, or not an entry,
/// is skipped — see [`Entry::from_value`].
pub fn read_all(path: &Path) -> Result<Vec<Entry>, NodeError> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => {
            return Err(NodeError::new(format!("cannot read the memory at {}: {error}", path.display())));
        }
    };
    Ok(text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .filter_map(|value| Entry::from_value(&value))
        .collect())
}

/// Fold the file onto one entry per key, the last write winning, newest last.
pub fn fold(entries: Vec<Entry>) -> Vec<Entry> {
    let mut by_key: BTreeMap<String, (usize, Entry)> = BTreeMap::new();
    for (position, entry) in entries.into_iter().enumerate() {
        by_key.insert(entry.key.clone(), (position, entry));
    }
    let mut folded: Vec<(usize, Entry)> = by_key.into_values().collect();
    folded.sort_by_key(|(position, _)| *position);
    folded.into_iter().map(|(_, entry)| entry).collect()
}

/// The entries a query matches, newest first.
///
/// Every whitespace-separated term has to appear somewhere in the entry, which
/// is the keyword arm and nothing more: a memory is text a person can predict,
/// so a query either names words that are in it or finds nothing. An empty query
/// is "what do I already know", answered with the newest [`RECALL_LIMIT`].
pub fn recall(entries: &[Entry], query: &str, limit: usize) -> Vec<Entry> {
    let terms: Vec<String> = query.split_whitespace().map(str::to_lowercase).collect();
    let mut matched: Vec<Entry> = entries
        .iter()
        .filter(|entry| {
            let haystack = entry.haystack();
            terms.iter().all(|term| haystack.contains(term.as_str()))
        })
        .cloned()
        .collect();
    matched.reverse();
    matched.truncate(limit);
    matched
}

/// The recalled entries as the block an agent reads.
///
/// One line per memory, oldest first when there is no query and in the recall's
/// own order otherwise, and no keys in the prose: an agent reads what was
/// remembered, and a person reads the keys in the file.
pub fn context_text(entries: &[Entry]) -> String {
    entries.iter().map(|entry| format!("- {}", entry.text.trim())).collect::<Vec<String>>().join("\n")
}

/// Write *entries*, holding the folded memory to *max* distinct keys.
///
/// The rewrite is beside-then-rename, so a crash mid-write leaves the file the
/// previous write produced. An empty memory removes nothing: a call that writes
/// no entries is a read.
pub fn write_all(path: &Path, entries: &[Entry], max: usize) -> Result<usize, NodeError> {
    let kept = trim(fold(entries.to_vec()), max);
    if let Some(dir) = path.parent().filter(|dir| !dir.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)
            .map_err(|error| NodeError::new(format!("cannot create {}: {error}", dir.display())))?;
    }
    let mut text = String::new();
    for entry in &kept {
        text.push_str(&entry.to_value().to_string());
        text.push('\n');
    }
    let partial =
        path.with_extension(format!("{}.tmp", path.extension().and_then(|e| e.to_str()).unwrap_or("jsonl")));
    std::fs::write(&partial, text)
        .map_err(|error| NodeError::new(format!("cannot write {}: {error}", partial.display())))?;
    std::fs::rename(&partial, path).map_err(|error| {
        let _ = std::fs::remove_file(&partial);
        NodeError::new(format!("cannot replace the memory at {}: {error}", path.display()))
    })?;
    Ok(kept.len())
}

/// *entries* with the oldest distinct keys dropped until it fits *max*.
pub fn trim(entries: Vec<Entry>, max: usize) -> Vec<Entry> {
    let max = max.max(1);
    if entries.len() <= max {
        return entries;
    }
    entries[entries.len() - max..].to_vec()
}

/// The `silk_toolset` descriptor one memory describes.
pub fn toolset(path: &Path, namespace: &str) -> Value {
    let at = path.display().to_string();
    json!({
        "recipe": [{
            "source": "memory",
            "path": at,
            "namespace": namespace,
            "tools": TOOLS,
        }],
        "namespace": namespace,
        "path": at,
        "tools": TOOLS,
    })
}

/// The status line: what was written, what was recalled of what is held.
pub fn status(written: usize, shown: usize, held: usize, namespace: &str) -> String {
    format!("{written} written · {shown} of {held} recalled · {namespace}")
}
