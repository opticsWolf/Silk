// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The ACP kind's branch data and the pure choices about a session.
//!
//! A branch names the agent session it continues in its `extra`. A fork or
//! rewind can instead leave an [`Origin`], which the next run takes only after
//! it has opened a session. This module keeps that data, the option-list
//! mapping, and the text sent when an agent cannot continue the old session.

use std::collections::BTreeMap;

use serde_json::{json, Value};
use silk_acp::client::{Choice, ChoiceKind};

use super::talk::{AgentChoice, AgentOption, Branch, Origin, Talk};

/// A session an agent can be asked to open again.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Resume {
    pub session: String,
    /// Which agent has it, and for which folder.
    pub agent: String,
    pub cwd: String,
}

impl Resume {
    pub fn to_value(&self) -> Value {
        json!({"session": self.session, "agent": self.agent, "cwd": self.cwd})
    }

    pub fn from_value(value: &Value) -> Option<Self> {
        let text = |name: &str| value[name].as_str().filter(|text| !text.is_empty()).map(str::to_string);
        Some(Resume { session: text("session")?, agent: text("agent")?, cwd: text("cwd")? })
    }
}

/// The session a branch continues, when its agent and folder still match.
pub fn resume_of(branch: &Branch) -> Option<Resume> {
    Resume::from_value(&branch.extra)
}

/// Put the session a run opened on its branch.
pub fn set_resume(branch: &mut Branch, resume: &Resume) {
    if branch.extra.get("session").and_then(Value::as_str) != Some(resume.session.as_str()) {
        if let Some(fields) = branch.extra.as_object_mut() {
            fields.remove("last_cursor");
        }
    }
    branch.extra["session"] = json!(resume.session);
    branch.extra["agent"] = json!(resume.agent);
    branch.extra["cwd"] = json!(resume.cwd);
}

/// The newest cursor for *session*, and no cursor belonging to another one.
pub fn last_cursor(branch: &Branch, session: &str) -> Option<Origin> {
    let cursor = branch.extra.get("last_cursor")?;
    if cursor.get("session")?.as_str()? != session {
        return None;
    }
    Some(Origin { session: session.to_string(), cursor: Some(cursor.get("id")?.as_str()?.to_string()) })
}

/// Remember the newest cursor a session sent, for the next turn and a restart.
pub fn remember_cursor(branch: &mut Branch, session: &str, cursor: &str) {
    branch.extra["last_cursor"] = json!({"session": session, "id": cursor});
}

/// Our name for a choice kind. The agent's own id stays in [`Choice::id`].
fn pick_id(kind: ChoiceKind) -> Option<&'static str> {
    match kind {
        ChoiceKind::Model => Some("model"),
        ChoiceKind::Effort => Some("effort"),
        ChoiceKind::Other => None,
    }
}

/// The agent choice a panel pick names.
pub fn choice_for<'a>(choices: &'a [Choice], pick: &str) -> Option<&'a Choice> {
    choices.iter().find(|choice| pick_id(choice.kind) == Some(pick))
}

/// The current value's human name.
pub fn choice_name(choice: &Choice) -> String {
    choice
        .values
        .iter()
        .find(|value| value.value == choice.value)
        .map(|value| value.name.clone())
        .unwrap_or_else(|| choice.value.clone())
}

/// The values a session started with, by our panel pick ids.
pub fn first_choices(choices: &[Choice]) -> BTreeMap<String, String> {
    choices
        .iter()
        .filter_map(|choice| Some((pick_id(choice.kind)?.to_string(), choice.value.clone())))
        .collect()
}

/// Copy the agent's model and effort lists into the shared talk. Lists with
/// fewer than two values are not picks, but still supply the current model and
/// the value an empty pick returns to.
pub fn sync_options(talk: &mut Talk, agent: &str, choices: &[Choice]) {
    let mut options = Vec::new();
    let mut model = None;
    for choice in choices {
        let Some(id) = pick_id(choice.kind) else { continue };
        if choice.kind == ChoiceKind::Model {
            model = Some(choice_name(choice));
        }
        if choice.values.len() < 2 {
            continue;
        }
        options.push(AgentOption {
            id: id.to_string(),
            label: if choice.kind == ChoiceKind::Model { "Model" } else { "Effort" }.to_string(),
            value: choice.value.clone(),
            choices: choice
                .values
                .iter()
                .map(|value| AgentChoice {
                    value: value.value.clone(),
                    label: value.name.clone(),
                    note: value.note.clone(),
                })
                .collect(),
        });
    }
    talk.options = options;
    talk.options_agent = Some(agent.to_string());
    talk.model = model;
}

/// How much of one tool argument or answer goes into fallback context.
const CONTEXT_FIELD_CHARS: usize = 500;
/// How many of the newest history characters go into fallback context.
const CONTEXT_CHARS: usize = 60_000;

fn cut(text: &str, limit: usize) -> String {
    if text.chars().count() <= limit {
        return text.to_string();
    }
    let mut kept: String = text.chars().take(limit.saturating_sub(1)).collect();
    kept.push('…');
    kept
}

fn value_text(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

fn newest(text: &str, limit: usize) -> String {
    let count = text.chars().count();
    if count <= limit {
        return text.to_string();
    }
    text.chars().skip(count - limit).collect()
}

/// The kept conversation as text before *message*, for a new session that
/// cannot resume or fork the old one. Only this prompt carries the prefix; the
/// node's own turns and Transcript keep just the person's message.
pub fn conversation_text(turns: &[Value], message: &str) -> String {
    let mut blocks = Vec::new();
    for turn in turns {
        let role = turn.get("role").and_then(Value::as_str).unwrap_or_default();
        let content = turn.get("content").and_then(Value::as_str).unwrap_or_default();
        match role {
            "user" => blocks.push(format!("User: {content}")),
            "assistant" => {
                let calls = turn.get("tool_calls").and_then(Value::as_array).cloned().unwrap_or_default();
                if !content.is_empty() || calls.is_empty() {
                    blocks.push(format!("Assistant: {content}"));
                }
                for call in calls {
                    let name = call.get("tool_name").and_then(Value::as_str).unwrap_or("tool");
                    let args = call.get("tool_args").cloned().unwrap_or(Value::Null);
                    blocks.push(format!("Tool {name}: {}", cut(&value_text(&args), CONTEXT_FIELD_CHARS)));
                }
            }
            "tool" => {
                let name = turn.get("name").and_then(Value::as_str).unwrap_or("tool");
                blocks.push(format!("Tool {name}: {}", cut(content, CONTEXT_FIELD_CHARS)));
            }
            _ => {}
        }
    }
    let history = newest(&blocks.join("\n\n"), CONTEXT_CHARS);
    format!("This is the conversation so far. Continue it.\n\n{history}\n\n{message}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use silk_acp::client::ChoiceValue;

    fn choice(id: &str, kind: ChoiceKind, value: &str, values: &[&str]) -> Choice {
        Choice {
            id: id.to_string(),
            name: id.to_string(),
            kind,
            value: value.to_string(),
            values: values
                .iter()
                .map(|value| ChoiceValue { value: value.to_string(), name: value.to_string(), note: None })
                .collect(),
        }
    }

    #[test]
    fn options_use_our_ids_but_keep_the_agents_choice_for_setting() {
        let choices = vec![
            choice("model-id", ChoiceKind::Model, "sonnet", &["sonnet", "opus"]),
            choice("effort-id", ChoiceKind::Effort, "high", &["high"]),
            choice("other", ChoiceKind::Other, "one", &["one", "two"]),
        ];
        let mut talk = Talk::new("c");
        sync_options(&mut talk, "claude-code", &choices);
        assert_eq!(talk.options.len(), 1, "a one-value list is not a pick");
        assert_eq!(talk.options[0].id, "model");
        assert_eq!(talk.options[0].label, "Model");
        assert_eq!(talk.model.as_deref(), Some("sonnet"));
        assert_eq!(talk.options_agent.as_deref(), Some("claude-code"));
        assert_eq!(choice_for(&choices, "model").map(|choice| choice.id.as_str()), Some("model-id"));
        assert_eq!(first_choices(&choices).get("effort").map(String::as_str), Some("high"));
        let saved = talk.to_state();
        assert_eq!(saved["options_agent"], "claude-code");
        assert_eq!(Talk::from_state(&saved).options_agent.as_deref(), Some("claude-code"));
    }

    #[test]
    fn fallback_context_names_turns_and_cuts_tool_fields() {
        let turns = vec![
            json!({"role": "user", "content": "one"}),
            json!({"role": "assistant", "content": "two", "tool_calls": [{
                "call_id": "c1", "tool_name": "write", "tool_args": {"text": "x".repeat(600)}
            }]}),
            json!({"role": "tool", "name": "write", "content": "y".repeat(600)}),
        ];
        let text = conversation_text(&turns, "three");
        assert!(text.starts_with("This is the conversation so far. Continue it.\n\nUser: one"));
        assert!(text.contains("Assistant: two\n\nTool write:"));
        assert!(text.ends_with("three"));
        assert!(!text.contains(&"x".repeat(501)));
        assert!(!text.contains(&"y".repeat(501)));
    }

    #[test]
    fn fallback_context_keeps_the_newest_sixty_thousand_characters() {
        let turns = vec![json!({"role": "user", "content": "a".repeat(70_000)})];
        let text = conversation_text(&turns, "last");
        let history = text
            .strip_prefix("This is the conversation so far. Continue it.\n\n")
            .and_then(|text| text.strip_suffix("\n\nlast"))
            .expect("the introduction and message are separate");
        assert_eq!(history.chars().count(), CONTEXT_CHARS);
        assert!(history.ends_with('a'));
    }

    #[test]
    fn a_cursor_is_never_used_for_another_session() {
        let mut branch = Talk::new("c").current().clone();
        remember_cursor(&mut branch, "s1", "c1");
        assert_eq!(last_cursor(&branch, "s1").and_then(|origin| origin.cursor).as_deref(), Some("c1"));
        assert!(last_cursor(&branch, "s2").is_none());
        set_resume(&mut branch, &Resume { session: "s2".into(), agent: "a".into(), cwd: "/w".into() });
        assert!(branch.extra.get("last_cursor").is_none());
    }
}
