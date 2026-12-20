// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Turns and runs over the session database's `history_*` ops (Python
//! `ledger.HistoryLedger`, §17, D65, D66).
//!
//! The server keeps runs, their turns, compactions and full-text recall
//! together with the transcript and plan. The old concept ids and payload
//! shapes stay at this seam so callers and tests keep the same model:
//!
//! | row | id | payload |
//! |---|---|---|
//! | run | `run:<run_id>` | `{kind:"run", run_id, agent, session, goal, started_at, status, turns, …}` |
//! | turn | `turn:<run_id>:<index>` | `{kind:"turn", run_id, index, role, text, at, tools, files}` |
//! | compaction | `compaction:<run_id>:<n>` | `{kind:"compaction", run_id, dropped, kept, rationale, at}` |
//!
//! Recall is the keyword arm (`history_recall`) only: Python fuses a vector
//! arm when an embedder is wired; that arrives with the model layer.

use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value as J};
use silk_okf::contract::{
    HistoryCompactParams, HistoryCompactionsParams, HistoryRecallParams, HistoryRunFinishParams,
    HistoryRunParams, HistoryRunStartParams, HistoryTouchedParams, HistoryTurnAppendParams,
    HistoryTurnsParams, HistoryUsedParams,
};
use silk_okf::ops::HistoryRecallHit;

use crate::error::{LedgerError, Result};
use crate::registry::{LedgerHandle, LedgerKind, LedgerRegistry};
use crate::time;
use crate::Payload;

pub const EDGE_IN_RUN: &str = "INRUN";
pub const EDGE_BY_AGENT: &str = "BYAGENT";
pub const EDGE_TOUCHED: &str = "TOUCHED";
pub const EDGE_USED: &str = "USED";
pub const EDGE_IN_SESSION: &str = "INSESSION";
pub const EDGE_SUPERSEDES: &str = "SUPERSEDES";

pub const KIND_TURN: &str = "turn";
pub const KIND_RUN: &str = "run";
pub const KIND_COMPACTION: &str = "compaction";

pub fn run_cid(run_id: &str) -> String {
    format!("run:{run_id}")
}

pub fn turn_cid(run_id: &str, index: i64) -> String {
    format!("turn:{run_id}:{index}")
}

pub fn session_cid(session: &str) -> String {
    format!("session:{session}")
}

/// `file:` plus the path in forward slashes (Python's `Path.as_posix()`).
pub fn file_cid(path: &str) -> String {
    let posix = if cfg!(windows) { path.replace('\\', "/") } else { path.to_string() };
    format!("file:{posix}")
}

pub fn tool_cid(name: &str) -> String {
    format!("tool:{name}")
}

pub fn compaction_cid(run_id: &str, index: usize) -> String {
    format!("compaction:{run_id}:{index}")
}

/// One recall hit, with enough identity to traverse onwards.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RecallHit {
    pub id: String,
    pub kind: String,
    pub run_id: String,
    pub index: Option<i64>,
    pub role: String,
    pub at: String,
    pub title: String,
    pub text: String,
    /// Comparable within one search only; negative BM25, so lower is better
    /// (the order the callers have always sorted on).
    pub score: f64,
    /// Which arm found it: `keyword` (the vector arm is not wired yet).
    pub via: String,
}

pub struct HistoryLedger {
    ledger: LedgerHandle,
}

fn objectify<T: Serialize>(value: T, kind: &str) -> Payload {
    let mut map = match serde_json::to_value(value) {
        Ok(J::Object(map)) => map,
        _ => serde_json::Map::new(),
    };
    map.insert("kind".into(), json!(kind));
    map
}

fn unknown_code(err: &silk_okf::Error, code: &str) -> bool {
    err.code() == Some(code)
}

/// Quote each whitespace-separated term so punctuation and bare operators in
/// a person's query are searched for, never parsed as full-text syntax.
fn escape_query(text: &str) -> String {
    text.split_whitespace()
        .map(|term| format!("\"{}\"", term.replace('"', "\"\"")))
        .collect::<Vec<_>>()
        .join(" ")
}

impl HistoryLedger {
    /// `root`'s history in its session database (`<root>/.silk/session.okf`).
    pub async fn open(root: impl AsRef<Path>) -> Result<Self> {
        Self::open_at(LedgerRegistry::global(), LedgerKind::History.path_in(root)).await
    }

    pub async fn open_at(registry: &LedgerRegistry, path: impl AsRef<Path>) -> Result<Self> {
        Ok(HistoryLedger { ledger: registry.acquire(path, LedgerKind::History).await? })
    }

    pub fn handle(&self) -> &LedgerHandle {
        &self.ledger
    }

    pub fn path(&self) -> &Path {
        self.ledger.path()
    }

    fn error(&self, op: &str, source: silk_okf::Error) -> LedgerError {
        self.ledger.store().error(op, source)
    }

    /// Assert the run and its identity (`history_run_start`), owned by this
    /// store so a crash can be reaped.
    pub async fn start_run(
        &self,
        run_id: &str,
        agent: &str,
        session: &str,
        goal: &str,
        _now: Option<&str>,
    ) -> Result<String> {
        let ops = self.ledger.store().ops();
        ops.history_run_start(&HistoryRunStartParams {
            run_id: run_id.to_string(),
            agent: Some(agent.to_string()),
            session: Some(session.to_string()),
            goal: Some(goal.to_string()),
            owner: Some(self.ledger.store().owner().to_string()),
            ..Default::default()
        })
        .await
        .map_err(|e| self.error("history_run_start", e))?;
        Ok(run_cid(run_id))
    }

    /// One turn, recording its tools and touched files with it. A turn with
    /// no `start_run` still gets a run to hang on.
    #[allow(clippy::too_many_arguments)]
    pub async fn record_turn(
        &self,
        run_id: &str,
        index: i64,
        role: &str,
        text: &str,
        tools: &[String],
        files: &[String],
        _now: Option<&str>,
    ) -> Result<String> {
        let ops = self.ledger.store().ops();
        let existed = match ops
            .history_run(&HistoryRunParams { run_id: run_id.to_string(), ..Default::default() })
            .await
        {
            Ok(_) => true,
            Err(e) if unknown_code(&e, "UNKNOWN_RUN") => false,
            Err(e) => return Err(self.error("history_run", e)),
        };
        ops.history_turn_append(&HistoryTurnAppendParams {
            run_id: run_id.to_string(),
            index,
            role: role.to_string(),
            text: Some(text.to_string()),
            tools: if tools.is_empty() { None } else { Some(tools.to_vec()) },
            files: if files.is_empty() { None } else { Some(files.to_vec()) },
            ..Default::default()
        })
        .await
        .map_err(|e| self.error("history_turn_append", e))?;
        if !existed {
            ops.history_run_start(&HistoryRunStartParams {
                run_id: run_id.to_string(),
                owner: Some(self.ledger.store().owner().to_string()),
                ..Default::default()
            })
            .await
            .map_err(|e| self.error("history_run_start", e))?;
        }
        Ok(turn_cid(run_id, index))
    }

    /// Supersede the run's status. A missing run is not an error.
    pub async fn finish_run(
        &self,
        run_id: &str,
        status: &str,
        summary: &str,
        _now: Option<&str>,
    ) -> Result<()> {
        let ops = self.ledger.store().ops();
        match ops
            .history_run_finish(&HistoryRunFinishParams {
                run_id: run_id.to_string(),
                status: status.to_string(),
                summary: Some(summary.to_string()),
                ..Default::default()
            })
            .await
        {
            Ok(_) => Ok(()),
            Err(e) if unknown_code(&e, "UNKNOWN_RUN") => Ok(()),
            Err(e) => Err(self.error("history_run_finish", e)),
        }
    }

    /// Record a compaction as a supersession event (§12, D24/D25).
    pub async fn compacted(
        &self,
        run_id: &str,
        dropped: &[i64],
        kept: i64,
        rationale: &str,
        _now: Option<&str>,
    ) -> Result<String> {
        let ops = self.ledger.store().ops();
        let out = ops
            .history_compact(&HistoryCompactParams {
                run_id: run_id.to_string(),
                dropped: dropped.to_vec(),
                kept: Some(kept),
                rationale: rationale.to_string(),
                ..Default::default()
            })
            .await
            .map_err(|e| self.error("history_compact", e))?;
        Ok(compaction_cid(run_id, out.index.max(0) as usize))
    }

    pub async fn run(&self, run_id: &str) -> Result<Option<Payload>> {
        let ops = self.ledger.store().ops();
        match ops.history_run(&HistoryRunParams { run_id: run_id.to_string(), ..Default::default() }).await {
            Ok(run) => Ok(Some(objectify(run, KIND_RUN))),
            Err(e) if unknown_code(&e, "UNKNOWN_RUN") => Ok(None),
            Err(e) => Err(self.error("history_run", e)),
        }
    }

    /// This run's turns, oldest first; without `include_superseded`, what
    /// the model would see now. `as_of` keeps turns recorded at or before it.
    pub async fn turns(
        &self,
        run_id: &str,
        include_superseded: bool,
        as_of: Option<&str>,
    ) -> Result<Vec<Payload>> {
        let ops = self.ledger.store().ops();
        let found = ops
            .history_turns(&HistoryTurnsParams {
                run_id: run_id.to_string(),
                include_superseded: Some(include_superseded),
                ..Default::default()
            })
            .await
            .map_err(|e| self.error("history_turns", e))?;
        Ok(found
            .into_iter()
            .filter(|turn| as_of.is_none_or(|ts| time::at_or_before(&turn.at, ts)))
            .map(|turn| objectify(turn, KIND_TURN))
            .collect())
    }

    /// Supersession events for this run, oldest first.
    pub async fn compactions(&self, run_id: &str) -> Result<Vec<Payload>> {
        let ops = self.ledger.store().ops();
        let found = ops
            .history_compactions(&HistoryCompactionsParams {
                run_id: run_id.to_string(),
                ..Default::default()
            })
            .await
            .map_err(|e| self.error("history_compactions", e))?;
        Ok(found.into_iter().map(|c| objectify(c, KIND_COMPACTION)).collect())
    }

    /// Files this run touched, sorted.
    pub async fn touched(&self, run_id: &str) -> Result<Vec<String>> {
        let ops = self.ledger.store().ops();
        ops.history_touched(&HistoryTouchedParams { run_id: Some(run_id.to_string()), ..Default::default() })
            .await
            .map_err(|e| self.error("history_touched", e))
    }

    /// Tools this run used, sorted.
    pub async fn used(&self, run_id: &str) -> Result<Vec<String>> {
        let ops = self.ledger.store().ops();
        ops.history_used(&HistoryUsedParams { run_id: Some(run_id.to_string()), ..Default::default() })
            .await
            .map_err(|e| self.error("history_used", e))
    }

    /// Search remembered turns (and, with `kinds`, runs) by keyword.
    /// An empty `kinds` keeps every kind.
    pub async fn recall(&self, query: &str, top_k: usize, kinds: &[&str]) -> Result<Vec<RecallHit>> {
        let text = query.trim();
        if text.is_empty() || top_k == 0 {
            return Ok(Vec::new());
        }
        let ops = self.ledger.store().ops();
        let params = |q: String| HistoryRecallParams {
            query: q,
            top_k: Some(top_k as i64),
            kinds: if kinds.is_empty() { None } else { Some(kinds.iter().map(|k| k.to_string()).collect()) },
            ..Default::default()
        };
        let escaped = escape_query(text);
        let found = match ops.history_recall(&params(text.to_string())).await {
            Ok(hits) => hits,
            Err(first) if escaped != text => match ops.history_recall(&params(escaped)).await {
                Ok(hits) => hits,
                Err(_) => return Err(self.error("history_recall", first)),
            },
            Err(e) => return Err(self.error("history_recall", e)),
        };
        Ok(found.into_iter().map(recall_hit).collect())
    }
}

fn recall_hit(hit: HistoryRecallHit) -> RecallHit {
    let id = match hit.kind.as_str() {
        KIND_TURN => turn_cid(&hit.run_id, hit.index.unwrap_or(0)),
        KIND_RUN => run_cid(&hit.run_id),
        _ => hit.id.clone(),
    };
    RecallHit {
        id,
        kind: hit.kind,
        run_id: hit.run_id,
        index: hit.index,
        role: hit.role.unwrap_or_default(),
        at: hit.at,
        title: hit.title.unwrap_or_default(),
        text: hit.text,
        score: -hit.score,
        via: match hit.via.as_str() {
            "fts" => "keyword".to_string(),
            other => other.to_string(),
        },
    }
}
