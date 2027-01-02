// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `ask_user`: ask the person a question and return their answer.
//!
//! A question is never an approval: it goes to the run's decision scope as a
//! [`QuestionRequest`](silk_core::QuestionRequest), the person answers with
//! typed text or a decline, and the tool returns that answer. If nobody can
//! show a typed answer, the run was stopped, or no answer came in time, the
//! call fails with what happened instead of guessing yes or no.

use std::sync::Arc;

use serde_json::{json, Map, Value as J};
use silk_core::decision::{
    DecisionScope, QuestionReply, QuestionRequest, MAX_QUESTION_CHOICE, MAX_QUESTION_CHOICES,
    MAX_QUESTION_PROMPT, MAX_QUESTION_REASON,
};
use silk_core::{Floor, FnTool, Risk, Tool, ToolCtx};

use crate::util::object;

/// The tool's name, as a toolbox tick names it.
pub const ASK_USER: &str = "ask_user";

/// How long a question may wait for a person. Like `delegate`, a question is
/// not cut by the general five-minute tool limit: a person may be away for
/// hours. Stop still ends the wait at once.
pub const ASK_USER_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(24 * 3600);

/// The `ask_user` tool over the run's decision scope.
pub fn ask_user() -> Arc<dyn Tool> {
    FnTool::new(
        ASK_USER,
        "Ask the person a question when their answer changes what you do next and you cannot find it \
         out yourself. Do not ask what you can check in the files or the task. Bundle related items into \
         one question, and offer up to five short choices when they help. Returns their typed answer; \
         a declined or unavailable answer says so and is never a yes to anything else. This is a \
         question, not a permission request: never use it to approve a tool call.",
        object(
            &[
                (
                    "prompt",
                    json!({
                        "type": "string",
                        "minLength": 1,
                        "maxLength": MAX_QUESTION_PROMPT,
                        "description": "The question to ask, complete enough to answer without guessing."
                    }),
                ),
                (
                    "reason",
                    json!({
                        "type": "string",
                        "maxLength": MAX_QUESTION_REASON,
                        "description": "Optional: why you need the answer."
                    }),
                ),
                (
                    "choices",
                    json!({
                        "type": "array",
                        "maxItems": MAX_QUESTION_CHOICES,
                        "description": "Optional suggested answers. The person may still write their own.",
                        "items": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": MAX_QUESTION_CHOICE
                        }
                    }),
                ),
            ],
            &["prompt"],
        ),
        |args: Map<String, J>, ctx: ToolCtx| async move {
            let read = parse_question(&args)?;
            let request = QuestionRequest {
                id: DecisionScope::next_id(),
                run_id: ctx.run_id.clone(),
                chain: ctx.decisions.chain().to_vec(),
                prompt: read.prompt,
                reason: read.reason,
                choices: read.choices,
            };
            request.check().map_err(|why| format!("ask_user was refused before asking: {why}"))?;
            match ctx.decisions.ask_question(&request, &ctx.control).await {
                QuestionReply::Answered(silk_core::QuestionAnswer::Text { text }) => Ok(text),
                QuestionReply::Answered(silk_core::QuestionAnswer::Declined) => {
                    Ok("The person declined to answer.".to_string())
                }
                QuestionReply::Unavailable(why) => Err(format!("ask_user is unavailable: {why}")),
                QuestionReply::Cancelled(why) => Err(format!("ask_user got no answer: {why}")),
            }
        },
    )
    .floor(Floor::ReadOnly)
    .risk(Risk::Low)
    .timeout(ASK_USER_TIMEOUT)
    .arc()
}

struct ParsedQuestion {
    prompt: String,
    reason: Option<String>,
    choices: Option<Vec<String>>,
}

/// Read the tool arguments without cutting anything; bounds are checked later
/// by [`QuestionRequest::check`].
fn parse_question(args: &Map<String, J>) -> Result<ParsedQuestion, String> {
    let prompt = match args.get("prompt") {
        Some(J::String(text)) => text.clone(),
        _ => return Err("ask_user needs a `prompt` string".into()),
    };
    if prompt.trim().is_empty() {
        return Err("ask_user needs a prompt that is not blank".into());
    }
    let reason = match args.get("reason") {
        None | Some(J::Null) => None,
        Some(J::String(text)) if text.trim().is_empty() => None,
        Some(J::String(text)) => Some(text.clone()),
        Some(_) => return Err("ask_user `reason` must be text".into()),
    };
    let choices = match args.get("choices") {
        None | Some(J::Null) => None,
        Some(J::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let Some(choice) = item.as_str() else {
                    return Err("ask_user `choices` must be a list of strings".into());
                };
                if choice.trim().is_empty() {
                    return Err("an ask_user choice cannot be blank".into());
                }
                out.push(choice.to_string());
            }
            if out.is_empty() {
                None
            } else {
                Some(out)
            }
        }
        Some(_) => return Err("ask_user `choices` must be a list of strings".into()),
    };
    Ok(ParsedQuestion { prompt, reason, choices })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn arguments_are_read_without_cutting_anything() {
        let args = json!({
            "prompt": "Which branch?",
            "reason": "To know what to push.",
            "choices": ["main", "release"]
        });
        let parsed = parse_question(args.as_object().unwrap()).unwrap();
        assert_eq!(parsed.prompt, "Which branch?");
        assert_eq!(parsed.reason.as_deref(), Some("To know what to push."));
        assert_eq!(parsed.choices.unwrap(), vec!["main", "release"]);
        assert!(parse_question(&json!({"prompt": "   "}).as_object().unwrap().clone()).is_err());
        assert!(parse_question(&json!({"prompt": 3}).as_object().unwrap().clone()).is_err());
        assert!(parse_question(&json!({"prompt": "x", "choices": ["a", 2]}).as_object().unwrap().clone())
            .is_err());
        // An over-long prompt is not cut here: the request check refuses it.
        let long = json!({"prompt": "x".repeat(MAX_QUESTION_PROMPT + 1)});
        let parsed = parse_question(long.as_object().unwrap()).unwrap();
        let request = QuestionRequest {
            id: "q".into(),
            run_id: "r".into(),
            chain: Vec::new(),
            prompt: parsed.prompt,
            reason: None,
            choices: None,
        };
        assert!(request.check().unwrap_err().contains(&MAX_QUESTION_PROMPT.to_string()));
    }

    #[test]
    fn the_tool_is_low_risk_read_only_and_never_asks_for_approval() {
        let tool = ask_user();
        assert_eq!(tool.name(), ASK_USER);
        assert_eq!(tool.floor(), Floor::ReadOnly);
        assert_eq!(tool.risk(), Risk::Low);
        assert!(!tool.always_ask());
        assert_eq!(tool.timeout(), Some(ASK_USER_TIMEOUT), "a person may be away for hours");
        assert_eq!(ASK_USER_TIMEOUT, std::time::Duration::from_secs(24 * 3600));
        assert!(tool.description().contains("Bundle related items"));
        assert!(tool.description().contains("never use it to approve"));
    }
}
