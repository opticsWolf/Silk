// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! MCP prompts as ordinary Silk tools (M-S10, §13).
//!
//! A prompt is a server-authored conversation starter: a name, the arguments
//! it takes, and the messages it renders into. Two read-only tools expose
//! them — `<server>__list_prompts` and `<server>__get_prompt` — so a model
//! can discover a server's prompts and fill one in without Silk having to
//! know what any of them mean (§9.5, D20).
//!
//! What is deliberately *not* a tool: one tool per prompt. A server can
//! advertise prompts it has not written yet, its roster changes without a
//! re-handshake, and a prompt whose arguments were baked into a schema would
//! be a second, stale copy of the server's own description. One `get_prompt`
//! that takes a name and the arguments the roster printed stays correct.
//!
//! Arguments are strings, because that is what the protocol says they are: a
//! number handed to `arguments` is refused here, where the message can name
//! the argument, rather than on the wire.

use async_trait::async_trait;
use rmcp::model::Prompt;
use serde_json::{Map as JsonMap, Value as J};
use silk_core::{Floor, Tool, ToolCtx};

use crate::resources::not_connected;
use crate::session::{McpSession, RenderedPrompt};
use crate::spec::McpServerSpec;
use crate::supervisor::{McpSupervisor, SessionKey};

/// The tool suffix a server's prompt roster becomes.
pub const LIST: &str = "list_prompts";

/// The tool suffix one prompt rendering becomes.
pub const GET: &str = "get_prompt";

/// `<server>__list_prompts`: the roster, read-only.
pub struct PromptList {
    name: String,
    description: String,
    supervisor: McpSupervisor,
    key: SessionKey,
}

impl PromptList {
    pub fn new(supervisor: McpSupervisor, spec: &McpServerSpec, key: SessionKey) -> Self {
        PromptList {
            name: spec.namespaced(LIST),
            description: format!(
                "List the MCP prompts '{}' offers, with the arguments each one takes. Read-only.",
                spec.id
            ),
            supervisor,
            key,
        }
    }
}

impl std::fmt::Debug for PromptList {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PromptList").field("name", &self.name).field("key", &self.key).finish()
    }
}

#[async_trait]
impl Tool for PromptList {
    fn name(&self) -> &str {
        &self.name
    }

    fn description(&self) -> &str {
        &self.description
    }

    fn parameters(&self) -> J {
        serde_json::json!({"type": "object", "properties": {}})
    }

    fn floor(&self) -> Floor {
        Floor::ReadOnly
    }

    async fn call(&self, _args: JsonMap<String, J>, _ctx: &ToolCtx) -> Result<String, String> {
        let Some(session) = self.supervisor.session(&self.key).await else {
            return Err(not_connected(&self.key));
        };
        Ok(listing(&session))
    }
}

/// `<server>__get_prompt`: one prompt, rendered with its arguments,
/// read-only.
pub struct PromptGet {
    name: String,
    description: String,
    supervisor: McpSupervisor,
    key: SessionKey,
}

impl PromptGet {
    pub fn new(supervisor: McpSupervisor, spec: &McpServerSpec, key: SessionKey) -> Self {
        PromptGet {
            name: spec.namespaced(GET),
            description: format!(
                "Render one MCP prompt of '{}' by name, with the arguments the server declared. \
                 Read-only.",
                spec.id
            ),
            supervisor,
            key,
        }
    }
}

impl std::fmt::Debug for PromptGet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PromptGet").field("name", &self.name).field("key", &self.key).finish()
    }
}

#[async_trait]
impl Tool for PromptGet {
    fn name(&self) -> &str {
        &self.name
    }

    fn description(&self) -> &str {
        &self.description
    }

    fn parameters(&self) -> J {
        serde_json::json!({
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "The prompt's name, as the server's list_prompts tool prints it."
                },
                "arguments": {
                    "type": "object",
                    "description": "The prompt's arguments, by the names the roster printed. A \
                                    prompt that takes none needs none.",
                    "additionalProperties": {"type": "string"}
                }
            },
            "required": ["name"]
        })
    }

    fn floor(&self) -> Floor {
        Floor::ReadOnly
    }

    async fn call(&self, args: JsonMap<String, J>, _ctx: &ToolCtx) -> Result<String, String> {
        let name = args
            .get("name")
            .and_then(|value| value.as_str())
            .map(str::trim)
            .filter(|name| !name.is_empty())
            .ok_or_else(|| {
                format!(
                    "'{}' needs a 'name' argument: the prompt to render, as the server's own \
                     list_prompts tool prints it.",
                    self.name
                )
            })?;
        let arguments = prompt_arguments(args.get("arguments"))?;
        let rendered =
            self.supervisor.get_prompt(&self.key, name, arguments).await.map_err(|e| e.to_string())?;
        Ok(transcript(&rendered))
    }
}

/// The prompt arguments the tool was given, as the strings the protocol
/// carries. An empty object is the same as no arguments: the server is not
/// asked to look at a `{}` nobody meant.
pub fn prompt_arguments(value: Option<&J>) -> Result<Option<JsonMap<String, J>>, String> {
    let mut out = JsonMap::new();
    match value {
        None | Some(J::Null) => return Ok(None),
        Some(J::Object(map)) => {
            for (key, value) in map {
                let Some(text) = value.as_str() else {
                    return Err(format!(
                        "the prompt argument '{key}' must be a string, not {value}: MCP prompts \
                         take text arguments."
                    ));
                };
                out.insert(key.clone(), J::String(text.to_string()));
            }
        }
        Some(other) => {
            return Err(format!("'arguments' must be a JSON object of name → string, not {other}."))
        }
    }
    Ok(if out.is_empty() { None } else { Some(out) })
}

/// What `<server>__list_prompts` prints for a live session.
pub fn listing(session: &McpSession) -> String {
    render(session.spec().id.as_str(), session.prompts())
}

/// The roster as text: one line per prompt, with the arguments it takes. A
/// required argument has no marker, an optional one ends in `?`.
pub fn render(server: &str, prompts: &[Prompt]) -> String {
    if prompts.is_empty() {
        return format!("'{server}' lists no prompts.");
    }
    let mut lines = vec![format!("'{server}' offers {} prompt(s):", prompts.len())];
    for prompt in prompts {
        let mut line = format!("  {}", prompt_signature(prompt));
        if let Some(description) = &prompt.description {
            line.push_str(&format!(" — {description}"));
        }
        lines.push(line);
        for argument in prompt.arguments.as_deref().unwrap_or_default() {
            if let Some(description) = &argument.description {
                lines.push(format!("    {}: {description}", argument.name));
            }
        }
    }
    lines.join("\n")
}

/// `greet(who, style?)`: how a prompt and its arguments are spelled in a
/// listing. One rule, so the tree and the tool agree about what a prompt
/// takes.
pub fn signature(name: &str, arguments: &[(String, bool)]) -> String {
    let shown: Vec<String> = arguments
        .iter()
        .map(|(name, required)| if *required { name.clone() } else { format!("{name}?") })
        .collect();
    if shown.is_empty() {
        name.to_string()
    } else {
        format!("{name}({})", shown.join(", "))
    }
}

/// [`signature`] for a prompt as the protocol spells it: a required
/// argument is one the server called required, and an argument that says
/// nothing is required (that is the protocol's own default).
pub fn prompt_signature(prompt: &Prompt) -> String {
    let arguments: Vec<(String, bool)> = prompt
        .arguments
        .as_deref()
        .unwrap_or_default()
        .iter()
        .map(|argument| (argument.name.clone(), argument.required.unwrap_or(true)))
        .collect();
    signature(&prompt.name, &arguments)
}

/// The prompt as a transcript: each message named by its role, then its
/// text. A single-message prompt renders as the text alone, because a
/// person pasting it does not need to be told who they are.
pub fn transcript(rendered: &RenderedPrompt) -> String {
    match rendered.messages.as_slice() {
        [] => rendered.text.clone(),
        [one] => one.text.clone(),
        many => many
            .iter()
            .map(|message| format!("[{}]\n{}", message.role, message.text))
            .collect::<Vec<_>>()
            .join("\n\n"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rmcp::model::PromptArgument;

    #[test]
    fn a_roster_names_the_prompt_its_arguments_and_its_description() {
        let greet = Prompt::new(
            "greet",
            Some("Say hello to someone."),
            Some(vec![
                PromptArgument::new("who").with_required(true).with_description("who to greet"),
                PromptArgument::new("style").with_required(false),
            ]),
        );
        let text = render("in-proc", &[greet]);
        assert!(text.contains("'in-proc' offers 1 prompt(s):"), "{text}");
        assert!(text.contains("greet(who, style?) — Say hello to someone."), "{text}");
        assert!(text.contains("who: who to greet"), "{text}");
        assert_eq!(render("in-proc", &[]), "'in-proc' lists no prompts.");
    }

    #[test]
    fn a_prompt_with_no_arguments_is_just_its_name() {
        let plain = Prompt::new("standup", None::<&str>, None);
        assert_eq!(prompt_signature(&plain), "standup");
        let text = render("in-proc", &[plain]);
        assert!(text.contains("standup"), "{text}");
        assert!(!text.contains('?'), "{text}");
    }

    #[test]
    fn arguments_are_strings_and_an_empty_object_means_none() {
        assert_eq!(prompt_arguments(None), Ok(None));
        assert_eq!(prompt_arguments(Some(&J::Null)), Ok(None));
        assert_eq!(prompt_arguments(Some(&serde_json::json!({}))), Ok(None));
        let given = prompt_arguments(Some(&serde_json::json!({"who": "Silk"}))).unwrap();
        assert_eq!(given.unwrap().get("who"), Some(&J::String("Silk".to_string())));
        let refused = prompt_arguments(Some(&serde_json::json!({"count": 3}))).unwrap_err();
        assert!(refused.contains("count") && refused.contains("string"), "{refused}");
        assert!(prompt_arguments(Some(&J::String("x".into()))).is_err());
    }

    #[test]
    fn a_prompt_renders_its_roles_when_there_is_more_than_one_message() {
        let rendered = RenderedPrompt {
            name: "greet".into(),
            description: None,
            messages: vec![
                crate::session::RenderedMessage { role: "user".into(), text: "Hello".into() },
                crate::session::RenderedMessage { role: "assistant".into(), text: "Hi!".into() },
            ],
            text: "Hello\n\nHi!".into(),
        };
        assert_eq!(transcript(&rendered), "[user]\nHello\n\n[assistant]\nHi!");
        let one = RenderedPrompt {
            messages: vec![crate::session::RenderedMessage { role: "user".into(), text: "Hello".into() }],
            text: "Hello".into(),
            ..rendered
        };
        assert_eq!(transcript(&one), "Hello");
    }
}
