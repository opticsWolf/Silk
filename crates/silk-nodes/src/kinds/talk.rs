// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The conversations of one agent node, as plain data.
//!
//! A kind owns a [`SharedTalk`] and takes a snapshot of the current branch when
//! a run starts. The panel reads the same value while the run works, so a
//! finished run can stamp its turns without replacing branches or picks it does
//! not know about. This module has no runtime and no agent-protocol types.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// One turn as the node's state keeps it: a `silk_core::Message` as JSON, plus
/// `id`, `at` and, for an agent that has one, `cursor`.
pub type Turn = Value;

/// How a branch that has not run yet gets its agent's memory.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Origin {
    pub session: String,
    pub cursor: Option<String>,
}

/// How full a branch's model context is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    pub used: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<u64>,
}

/// One value of an [`AgentOption`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentChoice {
    pub value: String,
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Something a person picks for an agent from a list. This is the node-side
/// serde twin of the agent-ui wire type; `silk-nodes` does not depend on Weave.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentOption {
    pub id: String,
    pub label: String,
    #[serde(default)]
    pub value: String,
    pub choices: Vec<AgentChoice>,
}

/// One conversation of a node.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Branch {
    /// The node's conversation id for this branch.
    pub id: String,
    pub parent: Option<String>,
    #[serde(default)]
    pub turns: Vec<Turn>,
    /// When this branch last changed, as RFC 3339.
    pub at: Option<String>,
    /// Set by a fork or rewind and taken by its next run.
    pub origin: Option<Origin>,
    /// `{used, size}`; `None` after a cut.
    pub usage: Option<Usage>,
    /// The kind's own data for this branch (session id, ledger id, …).
    #[serde(default = "empty_extra")]
    pub extra: Value,
}

fn empty_extra() -> Value {
    json!({})
}

/// All of a node's conversations and the choices a person made for it.
#[derive(Clone, Debug)]
pub struct Talk {
    branches: Vec<Branch>,
    current: usize,
    /// The model in use, for people.
    pub model: Option<String>,
    /// What a person picked: option id -> value.
    pub picks: BTreeMap<String, String>,
    /// The last option lists the agent reported.
    pub options: Vec<AgentOption>,
    /// Which agent those lists came from.
    pub options_agent: Option<String>,
    /// Whether the agent can cut its own session.
    pub cursors: bool,
}

/// The conversations shared by a node and its runs.
pub type SharedTalk = Arc<Mutex<Talk>>;

/// A change to a node's conversations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TalkEdit {
    Fork { entry: String },
    Rewind { entry: String },
    Switch { branch: String },
    Remove { branch: String },
}

/// Whether an edit names something missing or asks for something not allowed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TalkErrorKind {
    NotFound,
    Refused,
}

/// An edit error written as a sentence for a person.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TalkError {
    pub kind: TalkErrorKind,
    pub message: String,
}

impl TalkError {
    fn not_found(what: &str) -> Self {
        TalkError { kind: TalkErrorKind::NotFound, message: format!("no conversation entry {what:?}") }
    }

    fn branch(what: &str) -> Self {
        TalkError { kind: TalkErrorKind::NotFound, message: format!("no conversation {what:?}") }
    }

    fn refused(message: impl Into<String>) -> Self {
        TalkError { kind: TalkErrorKind::Refused, message: message.into() }
    }
}

impl std::fmt::Display for TalkError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for TalkError {}

fn next_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// A fallback conversation id that no saved or already restored branch holds.
fn unused_conv_id(unavailable: &BTreeSet<String>, mut candidate: impl FnMut() -> String) -> String {
    loop {
        let id = candidate();
        if !unavailable.contains(&id) {
            return id;
        }
    }
}

/// The turn an entry belongs to: a tool-call entry may add `#callN`.
pub fn entry_turn(entry: &str) -> &str {
    match entry.rfind("#call") {
        Some(at) if entry[at + 5..].chars().all(|c| c.is_ascii_digit()) && at + 5 < entry.len() => {
            &entry[..at]
        }
        _ => entry,
    }
}

/// A turn's stable id, when it has one.
pub fn turn_id(turn: &Turn) -> Option<&str> {
    turn.get("id").and_then(Value::as_str).filter(|id| !id.is_empty())
}

fn role(turn: &Turn) -> &str {
    turn.get("role").and_then(Value::as_str).unwrap_or_default()
}

fn text(turn: &Turn) -> &str {
    turn.get("content").and_then(Value::as_str).unwrap_or_default()
}

fn same_turn(before: &Turn, after: &Turn) -> bool {
    before.get("role") == after.get("role")
        && before.get("content") == after.get("content")
        && before.get("tool_calls") == after.get("tool_calls")
}

fn cursor_of(turn: &Turn) -> Option<Origin> {
    let cursor = turn.get("cursor")?;
    Some(Origin {
        session: cursor.get("session")?.as_str()?.to_string(),
        cursor: Some(cursor.get("id")?.as_str()?.to_string()),
    })
}

fn drop_session(extra: &mut Value) {
    if let Some(fields) = extra.as_object_mut() {
        fields.remove("session");
    }
}

/// The memory a cut branch starts from. An empty kept conversation has no
/// origin and no session; a fork that cut nothing keeps its own session.
fn origin_after_cut(removed: &[Turn], kept_empty: bool, extra: &mut Value) -> Option<Origin> {
    if kept_empty {
        drop_session(extra);
        return None;
    }
    if removed.is_empty() {
        return extra
            .get("session")
            .and_then(Value::as_str)
            .map(|session| Origin { session: session.to_string(), cursor: None });
    }
    let first_user = removed.iter().find(|turn| role(turn) == "user");
    match first_user.and_then(cursor_of) {
        Some(origin) => Some(origin),
        None => {
            drop_session(extra);
            None
        }
    }
}

/// Where an entry cuts a branch, and the draft a user entry carries.
fn cut_at(branch: &Branch, entry: &str) -> Result<(usize, Option<String>), TalkError> {
    let id = entry_turn(entry);
    let at = branch
        .turns
        .iter()
        .position(|turn| turn_id(turn) == Some(id))
        .ok_or_else(|| TalkError::not_found(entry))?;
    if role(&branch.turns[at]) == "user" {
        return Ok((at, Some(text(&branch.turns[at]).to_string())));
    }
    let next_user = branch.turns[at + 1..]
        .iter()
        .position(|turn| role(turn) == "user")
        .map(|next| at + 1 + next)
        .unwrap_or(branch.turns.len());
    Ok((next_user, None))
}

impl Talk {
    /// One empty conversation named *conv*.
    pub fn new(conv: impl Into<String>) -> Self {
        Talk {
            branches: vec![Branch {
                id: conv.into(),
                parent: None,
                turns: Vec::new(),
                at: None,
                origin: None,
                usage: None,
                extra: empty_extra(),
            }],
            current: 0,
            model: None,
            picks: BTreeMap::new(),
            options: Vec::new(),
            options_agent: None,
            cursors: false,
        }
    }

    /// The branch the next prompt continues.
    pub fn current(&self) -> &Branch {
        &self.branches[self.current]
    }

    /// The branch the next prompt continues, mutably.
    pub fn current_mut(&mut self) -> &mut Branch {
        &mut self.branches[self.current]
    }

    /// Every branch, oldest first.
    pub fn branches(&self) -> &[Branch] {
        &self.branches
    }

    /// Every branch mutably, for a kind applying ledger row ids to turns that
    /// branches share.
    pub fn branches_mut(&mut self) -> &mut [Branch] {
        &mut self.branches
    }

    /// One branch by id.
    pub fn branch(&self, id: &str) -> Option<&Branch> {
        self.branches.iter().find(|branch| branch.id == id)
    }

    /// Fork the current branch at *entry* and go to the new branch. The answer
    /// is the draft when the entry is a user's turn.
    pub fn fork(
        &mut self,
        entry: &str,
        new_id: impl Into<String>,
        now: impl AsRef<str>,
    ) -> Result<Option<String>, TalkError> {
        if self.branches.len() >= 12 {
            return Err(TalkError::refused("a node keeps 12 conversations; delete one first"));
        }
        let new_id = new_id.into();
        if self.branches.iter().any(|branch| branch.id == new_id) {
            return Err(TalkError::refused(format!("conversation {new_id:?} already exists")));
        }
        let (cut, draft) = cut_at(self.current(), entry)?;
        let parent = self.current();
        let kept = parent.turns[..cut].to_vec();
        let removed = parent.turns[cut..].to_vec();
        let mut extra = parent.extra.clone();
        let origin = origin_after_cut(&removed, kept.is_empty(), &mut extra);
        let usage = if removed.is_empty() { parent.usage } else { None };
        self.branches.push(Branch {
            id: new_id,
            parent: Some(parent.id.clone()),
            turns: kept,
            at: Some(now.as_ref().to_string()),
            origin,
            usage,
            extra,
        });
        self.current = self.branches.len() - 1;
        Ok(draft)
    }

    /// Drop what follows *entry* from the current branch. Other branches keep
    /// their turns. The answer is the draft when the entry is a user's turn.
    pub fn rewind(&mut self, entry: &str, now: impl AsRef<str>) -> Result<Option<String>, TalkError> {
        let (cut, draft) = cut_at(self.current(), entry)?;
        if cut == self.current().turns.len() {
            return Err(TalkError::refused("there is nothing after this"));
        }
        let removed = self.current().turns[cut..].to_vec();
        let kept_empty = cut == 0;
        let current = self.current_mut();
        current.turns.truncate(cut);
        current.origin = origin_after_cut(&removed, kept_empty, &mut current.extra);
        current.usage = None;
        current.at = Some(now.as_ref().to_string());
        Ok(draft)
    }

    /// Go to another branch.
    pub fn switch(&mut self, id: &str) -> Result<(), TalkError> {
        let at =
            self.branches.iter().position(|branch| branch.id == id).ok_or_else(|| TalkError::branch(id))?;
        self.current = at;
        Ok(())
    }

    /// Delete a branch that is not current.
    pub fn remove(&mut self, id: &str) -> Result<(), TalkError> {
        if self.current().id == id {
            return Err(TalkError::refused("this is the conversation in use"));
        }
        let at =
            self.branches.iter().position(|branch| branch.id == id).ok_or_else(|| TalkError::branch(id))?;
        self.branches.remove(at);
        if at < self.current {
            self.current -= 1;
        }
        Ok(())
    }

    /// Forget only the current branch's turns. It gets a new id and no parent;
    /// every other branch stays as it was.
    pub fn clear(&mut self, new_id: impl Into<String>) {
        let current = self.current_mut();
        current.id = new_id.into();
        current.parent = None;
        current.turns.clear();
        current.at = None;
        current.origin = None;
        current.usage = None;
        current.extra = empty_extra();
    }

    /// The last turn *id* shares with the current branch, when their common
    /// prefix has one.
    pub fn shared_with_current(&self, id: &str) -> Option<&str> {
        let branch = self.branch(id)?;
        let current = self.current();
        if branch.id == current.id {
            return None;
        }
        let mut shared = None;
        for (left, right) in branch.turns.iter().zip(&current.turns) {
            let Some(id) = turn_id(left) else { break };
            if Some(id) != turn_id(right) {
                break;
            }
            shared = Some(id);
        }
        shared
    }

    /// The first line of the branch's first own user turn, at most 60 chars.
    pub fn label_of(&self, id: &str) -> String {
        let Some(branch) = self.branch(id) else { return "New branch".to_string() };
        let start = match branch.parent.as_deref().and_then(|parent| self.branch(parent)) {
            Some(parent) => common_prefix(branch, parent),
            None => 0,
        };
        branch.turns[start..]
            .iter()
            .find(|turn| role(turn) == "user")
            .map(|turn| {
                let first = text(turn).lines().next().unwrap_or_default().trim();
                if first.is_empty() {
                    "New branch".to_string()
                } else {
                    first.chars().take(60).collect()
                }
            })
            .unwrap_or_else(|| "New branch".to_string())
    }

    /// Put a run's new list of messages in place of the current branch's turns.
    /// Equal turns at the front, and at the back after a rewritten front, keep
    /// their ids, times and cursors. New turns keep an id or time they already
    /// carry; the rest get a fresh id and *now*.
    pub fn stamp(&mut self, turns: Vec<Turn>, now: impl AsRef<str>) {
        let now = now.as_ref();
        let old = self.current().turns.clone();
        let mut prefix = 0;
        while prefix < old.len() && prefix < turns.len() && same_turn(&old[prefix], &turns[prefix]) {
            prefix += 1;
        }
        // Match the rest from the back too. Searching backwards past new trailing
        // turns is what keeps ids through a compaction followed by a new answer.
        let mut matched = vec![None; turns.len()];
        for (index, slot) in matched.iter_mut().enumerate().take(prefix) {
            *slot = Some(index);
        }
        let mut old_at = old.len();
        let mut new_at = turns.len();
        while old_at > prefix && new_at > prefix {
            let old_index = old_at - 1;
            if same_turn(&old[old_index], &turns[new_at - 1]) {
                matched[new_at - 1] = Some(old_index);
                old_at -= 1;
                new_at -= 1;
                continue;
            }
            let found = (prefix..new_at - 1).rev().find(|index| same_turn(&old[old_index], &turns[*index]));
            if let Some(found) = found {
                matched[found] = Some(old_index);
                old_at -= 1;
                new_at = found;
            } else {
                old_at -= 1;
            }
        }
        let mut stamped = turns;
        for (index, turn) in stamped.iter_mut().enumerate() {
            let Some(fields) = turn.as_object_mut() else { continue };
            if let Some(old_at) = matched[index] {
                for key in ["id", "at", "cursor"] {
                    fields.remove(key);
                    if let Some(value) = old[old_at].get(key) {
                        fields.insert(key.to_string(), value.clone());
                    }
                }
            }
            if !fields.contains_key("id") {
                let id = self.fresh_turn_id();
                fields.insert("id".to_string(), json!(id));
            }
            if !fields.contains_key("at") {
                fields.insert("at".to_string(), json!(now));
            }
        }
        let current = self.current_mut();
        current.turns = stamped;
        current.at = Some(now.to_string());
    }

    fn fresh_turn_id(&self) -> String {
        loop {
            let candidate = format!("t{}", next_id());
            if self
                .branches
                .iter()
                .flat_map(|branch| &branch.turns)
                .all(|turn| turn_id(turn) != Some(candidate.as_str()))
            {
                return candidate;
            }
        }
    }

    /// The saved graph state. The current branch keeps the released version's
    /// top-level `conv_id`, `history` and kind keys; the other branches are
    /// whole under `branches`.
    pub fn to_state(&self) -> Value {
        let current = self.current();
        let mut state = current.extra.as_object().cloned().unwrap_or_default();
        state.insert("conv_id".to_string(), json!(current.id));
        state.insert("parent".to_string(), json!(current.parent));
        state.insert("history".to_string(), json!(current.turns));
        state.insert(
            "branches".to_string(),
            json!(self.branches.iter().filter(|b| b.id != current.id).collect::<Vec<_>>()),
        );
        state.insert("current_index".to_string(), json!(self.current));
        state.insert("picks".to_string(), json!(self.picks));
        state.insert("options".to_string(), json!(self.options));
        state.insert("options_agent".to_string(), json!(self.options_agent));
        state.insert("model".to_string(), json!(self.model));
        state.insert("usage".to_string(), json!(current.usage));
        state.insert("origin".to_string(), json!(current.origin));
        state.insert("at".to_string(), json!(current.at));
        state.insert("cursors".to_string(), json!(self.cursors));
        Value::Object(state)
    }

    /// Restore [`to_state`](Self::to_state), including a released graph's old
    /// top-level history. Old turns get `h0`, `h1`, … once; existing ids never
    /// change.
    pub fn from_state(state: &Value) -> Talk {
        let mut unavailable: BTreeSet<String> = state
            .get("branches")
            .and_then(Value::as_array)
            .map(|branches| {
                branches
                    .iter()
                    .filter_map(|branch| branch.get("id").and_then(Value::as_str).map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();
        if let Some(id) = state.get("conv_id").and_then(Value::as_str).filter(|id| !id.is_empty()) {
            unavailable.insert(id.to_string());
        }
        let conv = state
            .get("conv_id")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| {
                let id = unused_conv_id(&unavailable, || format!("conv-{}", next_id()));
                unavailable.insert(id.clone());
                id
            });
        let current = branch_from_state(state, conv, true);
        let mut others: Vec<Branch> = state
            .get("branches")
            .and_then(Value::as_array)
            .map(|branches| {
                branches
                    .iter()
                    .filter(|branch| branch.get("id").and_then(Value::as_str) != Some(current.id.as_str()))
                    .map(|branch| {
                        let fallback = unused_conv_id(&unavailable, || format!("conv-{}", next_id()));
                        let restored = branch_from_state(branch, fallback, false);
                        unavailable.insert(restored.id.clone());
                        restored
                    })
                    .collect()
            })
            .unwrap_or_default();
        let current_index = state
            .get("current_index")
            .and_then(Value::as_u64)
            .map(|index| (index as usize).min(others.len()))
            .unwrap_or(0);
        others.insert(current_index, current);
        let mut talk = Talk {
            branches: others,
            current: current_index,
            model: state.get("model").and_then(Value::as_str).map(str::to_string),
            picks: state
                .get("picks")
                .cloned()
                .and_then(|picks| serde_json::from_value(picks).ok())
                .unwrap_or_default(),
            options: state
                .get("options")
                .cloned()
                .and_then(|options| serde_json::from_value(options).ok())
                .unwrap_or_default(),
            options_agent: state.get("options_agent").and_then(Value::as_str).map(str::to_string),
            cursors: state.get("cursors").and_then(Value::as_bool).unwrap_or(false),
        };
        talk.give_missing_ids();
        talk
    }

    fn give_missing_ids(&mut self) {
        let used: BTreeSet<String> = self
            .branches
            .iter()
            .flat_map(|branch| &branch.turns)
            .filter_map(|turn| turn_id(turn).map(str::to_string))
            .collect();
        let mut used = used;
        let mut next = 0u64;
        let order: Vec<usize> = std::iter::once(self.current)
            .chain((0..self.branches.len()).filter(|index| *index != self.current))
            .collect();
        for branch_at in order {
            for turn in &mut self.branches[branch_at].turns {
                if turn_id(turn).is_some() {
                    continue;
                }
                let id = loop {
                    let candidate = format!("h{next}");
                    next += 1;
                    if !used.contains(&candidate) {
                        break candidate;
                    }
                };
                used.insert(id.clone());
                if let Some(fields) = turn.as_object_mut() {
                    fields.insert("id".to_string(), json!(id));
                }
            }
        }
    }
}

fn common_prefix(left: &Branch, right: &Branch) -> usize {
    left.turns
        .iter()
        .zip(&right.turns)
        .take_while(|(a, b)| turn_id(a).is_some() && turn_id(a) == turn_id(b))
        .count()
}

fn branch_from_state(state: &Value, conv: String, current: bool) -> Branch {
    let mut extra = if current {
        let mut fields = state.as_object().cloned().unwrap_or_default();
        for key in [
            "conv_id",
            "parent",
            "history",
            "branches",
            "current_index",
            "picks",
            "options",
            "options_agent",
            "model",
            "usage",
            "origin",
            "at",
            "cursors",
        ] {
            fields.remove(key);
        }
        Value::Object(fields)
    } else {
        state.get("extra").cloned().unwrap_or_else(empty_extra)
    };
    if !extra.is_object() {
        extra = empty_extra();
    }
    let turns = if current { state.get("history") } else { state.get("turns") }
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    Branch {
        id: if current {
            conv
        } else {
            state
                .get("id")
                .and_then(Value::as_str)
                .filter(|id| !id.is_empty())
                .map(str::to_string)
                .unwrap_or(conv)
        },
        parent: state.get("parent").and_then(Value::as_str).map(str::to_string),
        turns,
        at: state.get("at").and_then(Value::as_str).map(str::to_string),
        origin: state.get("origin").cloned().and_then(|origin| serde_json::from_value(origin).ok()),
        usage: state.get("usage").cloned().and_then(|usage| serde_json::from_value(usage).ok()),
        extra,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use silk_core::Message;

    fn turn(id: &str, role: &str, content: &str) -> Turn {
        json!({"id": id, "at": "2026-01-01T00:00:00Z", "role": role, "content": content})
    }

    fn talk_with(turns: Vec<Turn>) -> Talk {
        Talk::from_state(&json!({
            "conv_id": "main",
            "history": turns,
            "session": "session-0",
            "ledger_conv_id": "ledger-0",
            "persisted_turns": 0
        }))
    }

    #[test]
    fn an_old_state_gets_ids_once_and_message_serde_ignores_our_keys() {
        let talk = Talk::from_state(&json!({
            "conv_id": "old",
            "history": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"}
            ],
            "ledger_conv_id": "ledger"
        }));
        assert_eq!(talk.current().turns[0]["id"], "h0");
        assert_eq!(talk.current().turns[1]["id"], "h1");
        assert!(serde_json::from_value::<Message>(talk.current().turns[0].clone()).is_ok());
        let saved = talk.to_state();
        let again = Talk::from_state(&saved);
        assert_eq!(again.current().turns, talk.current().turns);
        assert_eq!(again.to_state(), saved);
    }

    #[test]
    fn stamp_keeps_the_front_and_the_back_after_a_rewritten_front() {
        let mut talk = talk_with(vec![
            turn("a", "user", "one"),
            turn("b", "assistant", "two"),
            turn("c", "user", "three"),
        ]);
        talk.current_mut().turns[0]["cursor"] = json!({"session": "s", "id": "c0"});
        talk.stamp(
            vec![
                json!({"role": "user", "content": "summary"}),
                json!({"role": "assistant", "content": "two", "finish_reason": "stop"}),
                json!({"role": "user", "content": "three"}),
                json!({"role": "assistant", "content": "new"}),
            ],
            "2026-01-02T00:00:00Z",
        );
        let turns = &talk.current().turns;
        assert_eq!(turns[1]["id"], "b", "an equal back turn keeps its id");
        assert_eq!(turns[2]["id"], "c");
        assert_eq!(turns[0]["at"], "2026-01-02T00:00:00Z");
        assert_ne!(turns[3]["id"], "c");
        assert_eq!(turns[3]["at"], "2026-01-02T00:00:00Z");

        let mut front = talk_with(vec![turn("a", "user", "one"), turn("b", "assistant", "two")]);
        front.current_mut().turns[0]["cursor"] = json!({"session": "s", "id": "c0"});
        front.stamp(
            vec![
                json!({"role": "user", "content": "one"}),
                json!({"role": "assistant", "content": "two"}),
                json!({"role": "user", "content": "three"}),
            ],
            "2026-01-02T00:00:00Z",
        );
        assert_eq!(front.current().turns[0]["id"], "a");
        assert_eq!(front.current().turns[0]["cursor"]["id"], "c0");
        assert_eq!(front.current().turns[0]["at"], "2026-01-01T00:00:00Z");
    }

    #[test]
    fn a_user_entry_cuts_before_it_and_carries_the_draft_and_cursor() {
        let mut talk = talk_with(vec![
            turn("u1", "user", "first"),
            turn("a1", "assistant", "answer"),
            turn("u2", "user", "second\nline"),
            turn("a2", "assistant", "later"),
        ]);
        talk.current_mut().turns[2]["cursor"] = json!({"session": "session-0", "id": "cursor-2"});
        let draft = talk.fork("u2", "fork", "2026-01-02T00:00:00Z").unwrap();
        assert_eq!(draft.as_deref(), Some("second\nline"));
        assert_eq!(talk.current().id, "fork");
        assert_eq!(talk.current().parent.as_deref(), Some("main"));
        assert_eq!(talk.current().turns.len(), 2);
        assert_eq!(
            talk.current().origin,
            Some(Origin { session: "session-0".into(), cursor: Some("cursor-2".into()) })
        );
        assert_eq!(talk.current().usage, None);
        assert_eq!(talk.branch("main").unwrap().turns.len(), 4, "the parent is unchanged");
        assert_eq!(talk.shared_with_current("main"), Some("a1"));
    }

    #[test]
    fn a_tool_call_entry_cuts_after_its_whole_group() {
        let mut talk = talk_with(vec![
            turn("u1", "user", "first"),
            json!({"id": "a1", "role": "assistant", "content": "", "tool_calls": [{"call_id": "c1"}]}),
            turn("t1", "tool", "result"),
            turn("a2", "assistant", "answer"),
            turn("u2", "user", "next"),
        ]);
        let draft = talk.fork("a1#call0", "fork", "now").unwrap();
        assert_eq!(draft, None, "only the entry that is itself a user turn carries a draft");
        assert_eq!(talk.current().turns.len(), 4, "the call, result and answer stay together");
        assert_eq!(talk.current().turns[3]["id"], "a2");
    }

    #[test]
    fn a_fork_that_cuts_nothing_keeps_the_session_and_a_rewind_refuses_it() {
        let mut talk = talk_with(vec![turn("u1", "user", "one"), turn("a1", "assistant", "answer")]);
        talk.current_mut().usage = Some(Usage { used: 10, size: Some(100) });
        let draft = talk.fork("a1", "fork", "now").unwrap();
        assert_eq!(draft, None);
        assert_eq!(talk.current().origin, Some(Origin { session: "session-0".into(), cursor: None }));
        assert_eq!(talk.current().usage, Some(Usage { used: 10, size: Some(100) }));
        let error = talk.rewind("a1", "now").unwrap_err();
        assert_eq!(error.message, "there is nothing after this");
    }

    #[test]
    fn a_cut_without_a_cursor_drops_the_session_and_an_empty_cut_is_empty() {
        let mut talk = talk_with(vec![turn("u1", "user", "one"), turn("a1", "assistant", "answer")]);
        talk.rewind("u1", "now").unwrap();
        assert_eq!(talk.current().origin, None);
        assert!(talk.current().extra.get("session").is_none());
        assert!(talk.current().turns.is_empty());

        let mut forked = talk_with(vec![turn("u1", "user", "one")]);
        forked.fork("u1", "fork", "now").unwrap();
        assert_eq!(forked.current().origin, None);
        assert!(forked.current().extra.get("session").is_none());
        assert!(forked.current().turns.is_empty());
    }

    #[test]
    fn switch_remove_clear_and_labels_keep_the_other_branches() {
        let mut talk = talk_with(vec![turn("u1", "user", "first")]);
        talk.fork("u1", "fork", "now").unwrap();
        talk.stamp(vec![json!({"role": "user", "content": "a label that is long\nand ignored"})], "later");
        assert_eq!(talk.label_of("fork"), "a label that is long");
        assert_eq!(talk.label_of("main"), "first");
        talk.switch("main").unwrap();
        assert_eq!(talk.shared_with_current("fork"), None, "the fork has no turns in common");
        talk.remove("fork").unwrap();
        assert_eq!(talk.branches().len(), 1);
        assert_eq!(talk.remove("main").unwrap_err().message, "this is the conversation in use");

        talk.fork("u1", "fork", "now").unwrap();
        talk.switch("main").unwrap();
        talk.clear("fresh");
        assert_eq!(talk.current().id, "fresh");
        assert_eq!(talk.current().parent, None);
        assert!(talk.current().turns.is_empty());
        assert!(talk.branch("fork").is_some(), "Clear leaves the other branch alone");
    }

    #[test]
    fn the_twelfth_branch_is_refused_with_the_persons_sentence() {
        let mut talk = talk_with(vec![turn("u1", "user", "one"), turn("a1", "assistant", "answer")]);
        for index in 0..11 {
            talk.switch("main").unwrap();
            talk.fork("a1", format!("f{index}"), "now").unwrap();
        }
        talk.switch("main").unwrap();
        let error = talk.fork("a1", "one-too-many", "now").unwrap_err();
        assert_eq!(error.message, "a node keeps 12 conversations; delete one first");
    }

    #[test]
    fn fallback_conversation_ids_skip_ids_present_in_state() {
        let unavailable = BTreeSet::from(["conv-3".to_string(), "conv-4".to_string()]);
        let mut candidates = ["conv-3", "conv-4", "conv-5"].into_iter();
        assert_eq!(unused_conv_id(&unavailable, || candidates.next().unwrap().to_string()), "conv-5");

        let talk = Talk::from_state(&json!({
            "history": [],
            "branches": [{"id": "conv-1", "turns": []}, {"turns": []}]
        }));
        let ids: BTreeSet<&str> = talk.branches().iter().map(|branch| branch.id.as_str()).collect();
        assert_eq!(talk.branches().len(), 3);
        assert_eq!(ids.len(), talk.branches().len(), "a fallback never duplicates a saved id");
        let restored = Talk::from_state(&talk.to_state());
        assert_eq!(restored.branches().len(), 3, "no branch is filtered out on the next load");
    }

    #[test]
    fn state_round_trips_branch_order_origin_picks_options_and_usage() {
        let mut talk = talk_with(vec![turn("u1", "user", "one"), turn("a1", "assistant", "answer")]);
        talk.fork("a1", "fork", "now").unwrap();
        talk.switch("main").unwrap();
        talk.picks.insert("effort".to_string(), "high".to_string());
        talk.options.push(AgentOption {
            id: "effort".into(),
            label: "Effort".into(),
            value: String::new(),
            choices: vec![AgentChoice { value: "high".into(), label: "High".into(), note: None }],
        });
        talk.model = Some("model".into());
        talk.cursors = true;
        talk.current_mut().usage = Some(Usage { used: 20, size: Some(100) });
        let saved = talk.to_state();
        let restored = Talk::from_state(&saved);
        assert_eq!(restored.to_state(), saved);
        assert_eq!(restored.current().id, "main");
        assert_eq!(restored.branches().iter().map(|b| b.id.as_str()).collect::<Vec<_>>(), ["main", "fork"]);
        assert_eq!(
            restored.branch("fork").unwrap().origin,
            Some(Origin { session: "session-0".into(), cursor: None })
        );
        assert_eq!(restored.picks.get("effort").map(String::as_str), Some("high"));
        assert_eq!(restored.options, talk.options);
        assert_eq!(restored.model.as_deref(), Some("model"));
        assert!(restored.cursors);
    }

    #[test]
    fn labels_are_the_first_own_user_line_and_at_most_sixty_chars() {
        let mut talk = talk_with(vec![turn("u1", "user", "first")]);
        talk.fork("u1", "fork", "now").unwrap();
        let long = "x".repeat(80);
        talk.stamp(vec![json!({"role": "user", "content": format!("{long}\nsecond")})], "now");
        assert_eq!(talk.label_of("fork"), "x".repeat(60));
        assert_eq!(talk.label_of("missing"), "New branch");
    }

    #[test]
    fn extra_kind_keys_stay_on_their_own_branch() {
        let mut talk = talk_with(vec![turn("u1", "user", "one"), turn("a1", "assistant", "answer")]);
        talk.fork("a1", "fork", "now").unwrap();
        talk.current_mut().extra["ledger_conv_id"] = json!("ledger-fork");
        talk.switch("main").unwrap();
        talk.current_mut().extra["ledger_conv_id"] = json!("ledger-main");
        let restored = Talk::from_state(&talk.to_state());
        assert_eq!(restored.branch("main").unwrap().extra["ledger_conv_id"], "ledger-main");
        assert_eq!(restored.branch("fork").unwrap().extra["ledger_conv_id"], "ledger-fork");
        assert_eq!(restored.to_state()["ledger_conv_id"], "ledger-main");
        assert!(restored.to_state()["branches"]
            .as_array()
            .unwrap()
            .iter()
            .all(|branch| branch["id"] != "main"));
        assert!(restored.to_state().get("current_index").is_some());
    }
}
