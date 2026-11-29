// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Turns and runs as concepts, and `recall` over them (Python
//! `ledger.HistoryLedger`, §17, D65, D66).
//!
//! | concept | id | payload |
//! |---|---|---|
//! | run | `run:<run_id>` | `{kind: "run", run_id, agent, session, goal, started_at, status, turns, …}` |
//! | turn | `turn:<run_id>:<index>` | `{kind: "turn", run_id, index, role, text, at, tools, files}` |
//! | compaction | `compaction:<run_id>:<n>` | `{kind: "compaction", run_id, dropped, kept, rationale, at}` |
//! | session, tool, file | `session:<id>`, `tool:<name>`, `file:<posix path>` | `{kind, …}` |
//!
//! Edges: `INRUN` (turn → run), `BYAGENT`, `INSESSION`, `USED`, `TOUCHED`
//! (run → …) and `SUPERSEDES` (compaction → run, and → each dropped turn).
//! A compaction supersedes, it does not delete: the dropped rounds stay
//! readable, which is the point of keeping history here (D24/D25).
//!
//! Recall is the keyword arm (FTS5) only. Python fuses a vector arm when an
//! embedder is wired; that arrives with the model layer (Phase 4).

use std::collections::HashSet;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value as J};

use crate::error::Result;
use crate::registry::{LedgerHandle, LedgerKind, LedgerRegistry};
use crate::store::{self, Payload};
use crate::task::{agent_cid, ensure_agent};

pub const EDGE_IN_RUN: &str = "INRUN";
pub const EDGE_BY_AGENT: &str = "BYAGENT";
pub const EDGE_TOUCHED: &str = "TOUCHED";
pub const EDGE_USED: &str = "USED";
pub const EDGE_IN_SESSION: &str = "INSESSION";
pub const EDGE_SUPERSEDES: &str = "SUPERSEDES";

pub const KIND_TURN: &str = "turn";
pub const KIND_RUN: &str = "run";
pub const KIND_COMPACTION: &str = "compaction";

/// A run with more compaction events than this is not a run any more.
const COMPACTION_SCAN_LIMIT: usize = 512;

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
    /// BM25: lower is better, comparable within one search only.
    pub score: f64,
    /// Which arm found it: `keyword` (the vector arm is not wired yet).
    pub via: String,
}

pub struct HistoryLedger {
    ledger: LedgerHandle,
}

impl HistoryLedger {
    /// `root`'s history (`<root>/history.macrame`) in the process registry.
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

    /// Assert the run and its identity edges (D65, D60).
    pub async fn start_run(
        &self,
        run_id: &str,
        agent: &str,
        session: &str,
        goal: &str,
        now: Option<&str>,
    ) -> Result<String> {
        let now = now.map_or_else(store::now_iso, str::to_string);
        let db = self.ledger.db();
        let cid = run_cid(run_id);
        store::put(
            db,
            &cid,
            if goal.is_empty() { run_id } else { goal },
            &json!({
                "kind": KIND_RUN, "run_id": run_id, "agent": agent,
                "session": session, "goal": goal, "started_at": now,
                "status": "running", "turns": 0,
            }),
        )
        .await?;
        let mut edges = Vec::new();
        if !agent.is_empty() {
            ensure_agent(db, agent).await?;
            edges.push(store::edge(&cid, &agent_cid(agent), EDGE_BY_AGENT, &store::now(db)));
        }
        if !session.is_empty() {
            store::put(
                db,
                &session_cid(session),
                session,
                &json!({"kind": "session", "session_id": session}),
            )
            .await?;
            edges.push(store::edge(&cid, &session_cid(session), EDGE_IN_SESSION, &store::now(db)));
        }
        if !edges.is_empty() {
            db.write_bulk_atomic(edges).await?;
        }
        Ok(cid)
    }

    /// One turn, then its bookkeeping edges in one atomic write (D65). A
    /// crash between the two leaves a turn that happened with nothing known
    /// of what it touched, which is the honest answer.
    #[allow(clippy::too_many_arguments)]
    pub async fn record_turn(
        &self,
        run_id: &str,
        index: i64,
        role: &str,
        text: &str,
        tools: &[String],
        files: &[String],
        now: Option<&str>,
    ) -> Result<String> {
        let now = now.map_or_else(store::now_iso, str::to_string);
        let db = self.ledger.db();
        let cid = turn_cid(run_id, index);
        let rc = run_cid(run_id);
        store::put(
            db,
            &cid,
            &format!("{role} turn {index}"),
            &json!({
                "kind": KIND_TURN, "run_id": run_id, "index": index,
                "role": role, "text": text, "at": now,
                "tools": tools, "files": files,
            }),
        )
        .await?;

        let had_run = store::concept(db, &rc, None).await?.is_some();
        let mut edges = vec![store::edge(&cid, &rc, EDGE_IN_RUN, &store::now(db))];
        for name in tools {
            store::put(db, &tool_cid(name), name, &json!({"kind": "tool", "name": name})).await?;
            edges.push(store::edge(&rc, &tool_cid(name), EDGE_USED, &store::now(db)));
        }
        for path in files {
            store::put(db, &file_cid(path), path, &json!({"kind": "file", "path": path})).await?;
            edges.push(store::edge(&rc, &file_cid(path), EDGE_TOUCHED, &store::now(db)));
        }
        if !had_run {
            // A turn without a start_run still gets a run to hang on.
            self.start_run(run_id, "", "", "", Some(&now)).await?;
        }
        store::bulk(db, edges).await?;

        let mut body = match store::concept(db, &rc, None).await? {
            Some(n) => store::payload(&n),
            None => Payload::new(),
        };
        let turns = body.get("turns").and_then(J::as_i64).unwrap_or(0).max(index + 1);
        body.insert("turns".into(), json!(turns));
        body.insert("updated_at".into(), json!(now));
        let title =
            body.get("goal").and_then(J::as_str).filter(|g| !g.is_empty()).unwrap_or(run_id).to_string();
        store::put(db, &rc, &title, &J::Object(body)).await?;
        Ok(cid)
    }

    /// Supersede the run's status. Doctrine III: never a rewrite.
    pub async fn finish_run(
        &self,
        run_id: &str,
        status: &str,
        summary: &str,
        now: Option<&str>,
    ) -> Result<()> {
        let now = now.map_or_else(store::now_iso, str::to_string);
        let db = self.ledger.db();
        let Some(node) = store::concept(db, &run_cid(run_id), None).await? else {
            return Ok(());
        };
        let mut body = store::payload(&node);
        body.insert("status".into(), json!(status));
        body.insert("summary".into(), json!(summary));
        body.insert("finished_at".into(), json!(now));
        let title = if node.title.is_empty() { run_id.to_string() } else { node.title.clone() };
        store::put(db, &run_cid(run_id), &title, &J::Object(body)).await?;
        Ok(())
    }

    /// Record a compaction as a supersession event (§12, D24/D25).
    pub async fn compacted(
        &self,
        run_id: &str,
        dropped: &[i64],
        kept: i64,
        rationale: &str,
        now: Option<&str>,
    ) -> Result<String> {
        let now = now.map_or_else(store::now_iso, str::to_string);
        let db = self.ledger.db();
        let index = self.compactions(run_id).await?.len();
        let cid = compaction_cid(run_id, index);
        store::put(
            db,
            &cid,
            &format!("compaction {index}"),
            &json!({
                "kind": KIND_COMPACTION, "run_id": run_id,
                "dropped": dropped, "kept": kept,
                "rationale": rationale, "at": now,
            }),
        )
        .await?;
        let at = store::now(db);
        let mut edges = vec![store::edge(&cid, &run_cid(run_id), EDGE_SUPERSEDES, &at)];
        for i in dropped {
            edges.push(store::edge(&cid, &turn_cid(run_id, *i), EDGE_SUPERSEDES, &at));
        }
        store::bulk(db, edges).await?;
        Ok(cid)
    }

    pub async fn run(&self, run_id: &str) -> Result<Option<Payload>> {
        Ok(store::concept(self.ledger.db(), &run_cid(run_id), None).await?.map(|n| store::payload(&n)))
    }

    /// This run's turns, oldest first; without `include_superseded`, what
    /// the model would see now.
    pub async fn turns(
        &self,
        run_id: &str,
        include_superseded: bool,
        as_of: Option<&str>,
    ) -> Result<Vec<Payload>> {
        let db = self.ledger.db();
        let Some(run_node) = store::concept(db, &run_cid(run_id), as_of).await? else {
            return Ok(Vec::new());
        };
        let count = store::payload(&run_node).get("turns").and_then(J::as_i64).unwrap_or(0);
        let ids: Vec<String> = (0..count).map(|i| turn_cid(run_id, i)).collect();
        let mut rows: Vec<Payload> = store::concepts(db, &ids, as_of)
            .await?
            .iter()
            .map(store::payload)
            .filter(|b| b.get("kind").and_then(J::as_str) == Some(KIND_TURN))
            .collect();
        rows.sort_by_key(|r| r.get("index").and_then(J::as_i64).unwrap_or(0));
        if include_superseded {
            return Ok(rows);
        }
        let gone: HashSet<i64> = self
            .compactions(run_id)
            .await?
            .iter()
            .flat_map(|e| e.get("dropped").and_then(J::as_array).cloned().unwrap_or_default())
            .filter_map(|v| v.as_i64())
            .collect();
        Ok(rows
            .into_iter()
            .filter(|r| !gone.contains(&r.get("index").and_then(J::as_i64).unwrap_or(-1)))
            .collect())
    }

    /// Supersession events for this run, oldest first.
    pub async fn compactions(&self, run_id: &str) -> Result<Vec<Payload>> {
        let db = self.ledger.db();
        let mut events = Vec::new();
        for index in 0..COMPACTION_SCAN_LIMIT {
            match store::concept(db, &compaction_cid(run_id, index), None).await? {
                Some(n) => events.push(store::payload(&n)),
                None => break,
            }
        }
        Ok(events)
    }

    /// Files this run touched: a traversal, not a log scan.
    pub async fn touched(&self, run_id: &str) -> Result<Vec<String>> {
        self.names(run_id, EDGE_TOUCHED, "path").await
    }

    /// Tools this run used.
    pub async fn used(&self, run_id: &str) -> Result<Vec<String>> {
        self.names(run_id, EDGE_USED, "name").await
    }

    async fn names(&self, run_id: &str, kind: &str, field: &str) -> Result<Vec<String>> {
        let mut out: Vec<String> = store::related(self.ledger.db(), &run_cid(run_id), kind, None)
            .await?
            .iter()
            .map(|n| store::payload(n).get(field).and_then(J::as_str).unwrap_or("").to_string())
            .collect();
        out.sort();
        Ok(out)
    }

    /// Search remembered turns (and, with `kinds`, runs) by keyword.
    ///
    /// The query is quoted term by term, so punctuation or a bare `NOT` in
    /// what a person typed is a search, never a syntax error or an
    /// exclusion. An empty `kinds` keeps every kind.
    pub async fn recall(&self, query: &str, top_k: usize, kinds: &[&str]) -> Result<Vec<RecallHit>> {
        let text = query.trim();
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let db = self.ledger.db();
        let matched = macrame::vector::escape_fts5_query(text);
        if matched.is_empty() {
            return Ok(Vec::new());
        }
        // Kinds are filtered here, so over-fetch: a query whose best matches
        // are runs must still be able to return turns.
        let width = top_k.max(1) * 3;
        let ranked = macrame::vector::keyword_search(db.read_conn(), &matched, width, None, None).await?;
        let mut hits = Vec::new();
        for (cid, score) in ranked {
            let Some(node) = store::concept(db, &cid, None).await? else {
                continue;
            };
            let body = store::payload(&node);
            let kind = body.get("kind").and_then(J::as_str).unwrap_or("").to_string();
            if !kinds.is_empty() && !kinds.contains(&kind.as_str()) {
                continue;
            }
            let get = |k: &str| body.get(k).and_then(J::as_str).unwrap_or("").to_string();
            let text =
                body.get("text").or_else(|| body.get("goal")).and_then(J::as_str).unwrap_or("").to_string();
            hits.push(RecallHit {
                id: cid,
                kind,
                run_id: get("run_id"),
                index: body.get("index").and_then(J::as_i64),
                role: get("role"),
                at: get("at"),
                title: node.title.clone(),
                text,
                score,
                via: "keyword".into(),
            });
            if hits.len() >= top_k {
                break;
            }
        }
        Ok(hits)
    }
}
