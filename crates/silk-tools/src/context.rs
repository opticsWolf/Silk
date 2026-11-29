// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `compact_context` and `recall` (Python `context_tools.py`,
//! `recall_tool.py`).
//!
//! `compact_context` only records the request, in the run's signals; the
//! loop compacts before the next model call. `recall` searches the history
//! ledger of the working root, then the history of every other root the
//! box was given that already has one (memory follows the sandbox roots,
//! §22 q7). Hits from different roots are merged by BM25, lowest first;
//! scores from two indexes are a ranking, not a measurement, so each hit
//! says which root it came from.

use std::path::PathBuf;
use std::sync::Arc;

use serde_json::{json, Value as J};
use silk_core::{FnTool, Tool};
use silk_ledger::{HistoryLedger, LedgerKind, RecallHit};

use crate::util::{self, object, Args};

const COMPACTION_REQUESTED: &str =
    "Compaction requested. Older turns will be summarized before your next step, if there are enough of them to be worth it.";

pub fn compact_context() -> Arc<dyn Tool> {
    FnTool::new(
        "compact_context",
        "Summarize your older turns to free context, keeping the recent ones word for word. Use it between phases of a long task, when the earlier transcript is no longer needed verbatim. It costs a summarization request, so do not call it routinely.",
        object(
            &[(
                "focus",
                json!({"type": "string", "maxLength": 500, "default": "", "description": "What the summary must keep, e.g. 'the three failing test names and their errors'. Empty for a general summary."}),
            )],
            &[],
        ),
        |a: Args, ctx| async move {
            let focus = util::s(&a, "focus", "").trim().to_string();
            ctx.signals.lock().unwrap_or_else(|e| e.into_inner()).compaction = Some(focus);
            util::out(json!({"ok": true, "message": COMPACTION_REQUESTED}))
        },
    )
    .arc()
}

/// One ledger to search, and the root it belongs to.
#[derive(Clone)]
pub struct Memory {
    pub root: String,
    pub ledger: Arc<HistoryLedger>,
}

/// The ledgers `recall` reads: the working root's, then every other root
/// that already has a history file (opening one would create it).
pub async fn memories(working: &std::path::Path, others: &[PathBuf]) -> Vec<Memory> {
    let mut out = Vec::new();
    if let Ok(l) = HistoryLedger::open(working).await {
        out.push(Memory { root: working.to_string_lossy().into_owned(), ledger: Arc::new(l) });
    }
    for r in others {
        if silk_sandbox::path::same(r, working) || !LedgerKind::History.path_in(r).exists() {
            continue;
        }
        if let Ok(l) = HistoryLedger::open(r).await {
            out.push(Memory { root: r.to_string_lossy().into_owned(), ledger: Arc::new(l) });
        }
    }
    out
}

pub fn recall(memories: Vec<Memory>) -> Arc<dyn Tool> {
    let memories = Arc::new(memories);
    FnTool::new(
        "recall",
        "Search your own memory of earlier turns and runs -- including ones from previous sessions and ones dropped from the current context by compaction. Use it before asking the user to repeat something, or to check what was already tried.",
        object(
            &[
                ("query", json!({"type": "string", "minLength": 1, "description": "What to look for, in plain words (keyword search)."})),
                ("top_k", util::integer("How many hits to return (most relevant first).", 5, Some(1), Some(50))),
                ("scope", json!({"type": "string", "default": "turns", "description": "'turns' searches remembered conversation turns; 'runs' searches run goals and summaries; 'all' searches both."})),
                ("run_id", util::string_or_null("Optional: restrict the search to one run's history.")),
            ],
            &["query"],
        ),
        move |a: Args, _ctx| {
            let memories = memories.clone();
            async move {
                let query = util::s(&a, "query", "");
                let top_k = util::i(&a, "top_k", 5).clamp(1, 50) as usize;
                let kinds: &[&str] = match util::s(&a, "scope", "turns").to_lowercase().as_str() {
                    "runs" => &["run"],
                    "all" => &["turn", "run"],
                    _ => &["turn"],
                };
                let Some(first) = memories.first() else {
                    return util::out(json!({"ok": false, "query": query, "hits": [], "total": 0, "message": "memory is unavailable: no history ledger could be opened"}));
                };
                let mut hits: Vec<(String, RecallHit)> = match first.ledger.recall(&query, top_k, kinds).await {
                    Ok(h) => h.into_iter().map(|h| (first.root.clone(), h)).collect(),
                    Err(e) => {
                        return util::out(json!({"ok": false, "query": query, "hits": [], "total": 0, "message": format!("recall failed: {e}")}))
                    }
                };
                for m in memories.iter().skip(1) {
                    if let Ok(h) = m.ledger.recall(&query, top_k, kinds).await {
                        hits.extend(h.into_iter().map(|h| (m.root.clone(), h)));
                    }
                }
                hits.sort_by(|a, b| a.1.score.total_cmp(&b.1.score));
                hits.truncate(top_k);
                if let Some(run) = util::opt_s(&a, "run_id").filter(|r| !r.is_empty()) {
                    hits.retain(|(_, h)| h.run_id == run);
                }
                let rows: Vec<J> = hits
                    .iter()
                    .map(|(root, h)| {
                        json!({"id": h.id, "via": h.via, "root": root, "kind": h.kind, "run_id": h.run_id,
                               "role": h.role, "at": h.at, "text": util::chars(&h.text, 4000)})
                    })
                    .collect();
                let message = if rows.is_empty() { "nothing remembered matches that; try fewer words" } else { "" };
                util::out(json!({"ok": true, "query": query, "hits": rows.clone(), "total": rows.len(), "message": message}))
            }
        },
    )
    .arc()
}
