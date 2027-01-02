// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `ask_user` through a real `ToolBox`: the call's own limit is long, and an
//! answer that arrives ten minutes later still reaches the model.

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use serde_json::{json, Map};
use silk_core::decision::{
    Answerer, Decision, DecisionRequest, DecisionScope, QuestionAnswer, QuestionReply, QuestionRequest,
};
use silk_core::{BatchCtx, ToolBox, ToolRegistry};
use silk_tools::ask::{ask_user, ASK_USER_TIMEOUT};
use silk_wire::ToolCall;

struct SlowPerson;

#[async_trait]
impl Answerer for SlowPerson {
    async fn answer(&self, _request: &DecisionRequest) -> Decision {
        Decision::deny("this answerer only answers questions")
    }

    async fn answer_question(&self, request: &QuestionRequest) -> QuestionReply {
        assert_eq!(request.prompt, "Which branch?");
        // Ten minutes away from the keyboard, with tokio time paused.
        tokio::time::sleep(Duration::from_secs(10 * 60)).await;
        QuestionReply::Answered(QuestionAnswer::Text { text: "release".into() })
    }
}

#[tokio::test(start_paused = true)]
async fn an_answer_ten_minutes_later_still_arrives_under_the_tools_own_limit() {
    let tool = ask_user();
    assert_eq!(tool.timeout(), Some(ASK_USER_TIMEOUT));
    assert!(
        ASK_USER_TIMEOUT > silk_core::toolbox::DEFAULT_TOOL_TIMEOUT,
        "the tool must set its own limit, not inherit the five-minute one"
    );
    let toolbox = ToolBox::new().with(tool);
    let (mut ctx, _events) = BatchCtx::detached();
    ctx.run_id = "run-ask".into();
    ctx.decisions = DecisionScope::new(Arc::new(SlowPerson)).named("Asker");
    let mut args = Map::new();
    args.insert("prompt".into(), json!("Which branch?"));
    let call = ToolCall { call_id: "ask-1".into(), tool_name: "ask_user".into(), tool_args: args };

    let results = toolbox.execute_batch(vec![call], &ctx).await;
    assert_eq!(results.len(), 1);
    assert!(!results[0].error, "a ten-minute answer is not a timeout: {:?}", results[0]);
    assert_eq!(results[0].result, "release");
}
