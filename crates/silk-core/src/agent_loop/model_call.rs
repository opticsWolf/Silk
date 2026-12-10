// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Phase two of a round: one model answer, streamed, with transient failures
//! retried in place, fallback models switched to, and an overflow answered
//! with one compaction per run.

use futures::StreamExt;
use serde_json::Value as J;
use silk_wire::StreamEvent;

use super::events::RunEmitter;
use super::{AgentLoop, Attempt, ModelReply, ModelRequest, RoundState, RunState, StepOutcome};
use crate::calling::Transport;
use crate::compaction::Reason;
use crate::control::StopLevel;
use crate::engine::{CancelToken, GenParams, RequestStats};
use crate::hooks::HookEvent;
use crate::kw;
use crate::limits::{LimitExceeded, LimitKind};
use crate::message::Message;
use crate::model_errors::{classify_model_error, ModelErrorClass, ModelErrorKind};
use crate::outcome::RunOutcome;

/// Phase two's worker: one model answer for the loop it borrows. It holds
/// no state of its own; the loop's engine, limits and hooks do the work.
pub(super) struct ModelCaller<'a> {
    lp: &'a mut AgentLoop,
}

impl<'a> ModelCaller<'a> {
    pub(super) fn new(lp: &'a mut AgentLoop) -> Self {
        ModelCaller { lp }
    }

    fn model_failed(
        &self,
        message: &str,
        round: u32,
        truncated: bool,
        em: &mut RunEmitter<'_>,
    ) -> ModelErrorClass {
        let v = classify_model_error(message, truncated);
        self.lp.hooks.emit(
            HookEvent::OnModelRequestError,
            kw! {"error" => v.message, "kind" => v.kind.as_str(), "round_index" => round},
        );
        em.model_error(&v);
        v
    }

    /// One attempt at the stream, its deltas going out as they land. A
    /// request counts as soon as it is sent (a transient retry counts too, as
    /// Python's engine counts), and every delta is held against the output
    /// cap before it is shown.
    async fn stream_attempt(
        &mut self,
        st: &mut RunState,
        rs: &mut RoundState<'_>,
        em: &mut RunEmitter<'_>,
    ) -> Attempt {
        if let Err(e) = self.lp.limits.reserve(LimitKind::Request, 1.0) {
            return Attempt::OverLimit(e);
        }
        rs.full_text.clear();
        let cancel = CancelToken::new();
        self.lp.control.bind_abort(Some(cancel.clone()));
        let mut emitted = 0u64;
        let mut failed: Option<String> = None;
        let mut over: Option<LimitExceeded> = None;
        {
            let mut stream = self.lp.engine.stream_response(rs.gen, cancel.clone());
            while let Some(item) = stream.next().await {
                match item {
                    Ok(delta) => {
                        if let Err(e) = self.lp.limits.reserve(LimitKind::OutputTokens, 1.0) {
                            over = Some(e);
                            break;
                        }
                        rs.full_text.push_str(&delta);
                        emitted += 1;
                        st.total_tokens += 1;
                        let elapsed = st.start.elapsed().as_secs_f64();
                        em.emit(StreamEvent::Delta {
                            delta,
                            total_tokens: st.total_tokens,
                            cumulative_text: rs.full_text.clone(),
                            tps: if elapsed > 0.0 { st.total_tokens as f64 / elapsed } else { 0.0 },
                        });
                        if !em.alive {
                            cancel.cancel();
                        }
                    }
                    Err(e) => {
                        failed = Some(e.0);
                        break;
                    }
                }
                if cancel.is_cancelled() {
                    break;
                }
            }
        }
        self.lp.control.bind_abort(None);
        if let Some(e) = over {
            return Attempt::OverLimit(e);
        }
        match failed {
            Some(message) => Attempt::Failed { message, emitted },
            None => Attempt::Complete { cut: cancel.is_cancelled() },
        }
    }

    /// Phase two: one model answer, streamed. A transient failure is asked
    /// again in place — a 429 is not a reasoning step — and an endpoint that
    /// cannot be retried gives way to the next model in the chain. A
    /// classified overflow is answered with one compaction per run (D40).
    pub(super) async fn call_model(
        &mut self,
        st: &mut RunState,
        rs: &mut RoundState<'_>,
        req: ModelRequest,
        em: &mut RunEmitter<'_>,
    ) -> StepOutcome<ModelReply> {
        let cut = match self.prepare_attempt(st, rs, em).await.into_value() {
            Ok(cut) => cut,
            Err(step) => return step,
        };
        let stats = self.record_request(rs, &req, em);
        if let Err(step) = self.screen_answer(st, rs, cut, &stats, em).await.into_value() {
            return step;
        }
        StepOutcome::Continue(self.take_reply(st, rs, &stats, em))
    }

    /// Stream until one attempt lands: `Continue(cut)` once an answer
    /// arrived, whatever the failed attempts before it led to otherwise.
    async fn prepare_attempt(
        &mut self,
        st: &mut RunState,
        rs: &mut RoundState<'_>,
        em: &mut RunEmitter<'_>,
    ) -> StepOutcome<bool> {
        let mut attempt = 0u32;
        loop {
            match self.stream_attempt(st, rs, em).await {
                Attempt::OverLimit(e) => return StepOutcome::Stop(em.budget_stop(e)),
                Attempt::Complete { cut } => return StepOutcome::Continue(cut),
                Attempt::Failed { message, emitted } => {
                    match self.classify_model_error(&message, emitted, attempt, st, rs, em).await {
                        Recovery::Again(next) => attempt = next,
                        Recovery::Settled(step) => return step,
                    }
                }
            }
        }
    }

    /// What a failed attempt leads to: the same model again after a backoff
    /// (a transient failure that streamed nothing), the next model in the
    /// chain (one that cannot be retried), or the overflow/error verdict.
    async fn classify_model_error(
        &mut self,
        message: &str,
        emitted: u64,
        attempt: u32,
        st: &RunState,
        rs: &mut RoundState<'_>,
        em: &mut RunEmitter<'_>,
    ) -> Recovery {
        let verdict = self.model_failed(message, rs.round, false, em);
        if verdict.is_retryable() && emitted == 0 && attempt < self.lp.retry.retries {
            return match self.sleep_backoff(attempt, st, em).await {
                Some(stopped) => Recovery::Settled(StepOutcome::Stop(stopped)),
                None => Recovery::Again(attempt + 1),
            };
        }
        if emitted == 0 && !verdict.is_overflow() && self.switch_model(&verdict, em) {
            return Recovery::Again(0);
        }
        Recovery::Settled(self.overflow_or_error(verdict, rs, em).await)
    }

    /// Wait out one retry's backoff, cut short by a stop: the stopped run's
    /// outcome when a person halted it meanwhile.
    async fn sleep_backoff(
        &self,
        attempt: u32,
        st: &RunState,
        em: &mut RunEmitter<'_>,
    ) -> Option<RunOutcome> {
        let delay = self.lp.retry.delay(attempt);
        let control = self.lp.control.clone();
        tokio::select! {
            _ = tokio::time::sleep(delay) => {}
            _ = control.stopped() => {}
        }
        let level = self.lp.halted()?;
        Some(em.stopped(level, st.final_text(), self.lp.engine.last_stats(), st))
    }

    /// Give way to the next model in the chain, when there is one.
    fn switch_model(&mut self, verdict: &ModelErrorClass, em: &mut RunEmitter<'_>) -> bool {
        let from = self.lp.engine.model_name();
        let Some(to) = self.lp.engine.advance_model() else { return false };
        let (position, chain_length) = self.lp.engine.chain_position();
        em.emit(StreamEvent::ModelSwitch {
            from_model: from,
            to_model: to,
            position,
            chain_length,
            kind: verdict.kind.as_str().into(),
            error: verdict.message.clone(),
        });
        true
    }

    /// A model error that ends the round: only a classified overflow is
    /// answered with a compaction, once per run (D40); anything else ends
    /// the run.
    async fn overflow_or_error<T>(
        &mut self,
        verdict: ModelErrorClass,
        rs: &mut RoundState<'_>,
        em: &mut RunEmitter<'_>,
    ) -> StepOutcome<T> {
        if verdict.is_overflow()
            && !rs.overflow_compacted
            && self.lp.compact(Reason::Overflow, true, None, &mut rs.guard, em).await
        {
            rs.overflow_compacted = true;
            return StepOutcome::Retry;
        }
        StepOutcome::Stop(RunOutcome::ModelError { kind: verdict.kind, message: verdict.message })
    }

    /// The answer landed: count what it spent, and tell the hooks.
    fn record_request(
        &mut self,
        rs: &RoundState<'_>,
        req: &ModelRequest,
        em: &mut RunEmitter<'_>,
    ) -> RequestStats {
        self.lp.limits.record(LimitKind::InputTokens, req.prompt_tokens as f64);
        let stats = self.lp.engine.last_stats().clone();
        if let Some(cost) = stats.cost {
            self.lp.limits.record(LimitKind::Cost, cost);
            em.emit(StreamEvent::CostUpdate { cost: self.lp.limits.usage().cost, currency: String::new() });
        }
        self.lp.hooks.emit(
            HookEvent::AfterModelRequest,
            kw! {
                "round_index" => rs.round,
                "ok" => stats.error.is_none() && !stats.truncated,
                "finish_reason" => stats.finish_reason,
            },
        );
        stats
    }

    /// Everything that keeps a landed answer from being the round's answer:
    /// an interrupt, a cut, an error the engine reported, a truncation, or a
    /// `length` finish that means the window ran out.
    async fn screen_answer(
        &mut self,
        st: &mut RunState,
        rs: &mut RoundState<'_>,
        cut: bool,
        stats: &RequestStats,
        em: &mut RunEmitter<'_>,
    ) -> StepOutcome<()> {
        // Interrupted mid-answer: what was said stays said, the calls it was
        // building are dropped, and the next round takes the message.
        if self.lp.control.interrupt_pending() && self.lp.control.stop_level() == StopLevel::None {
            self.keep_interrupted(rs);
            return StepOutcome::Retry;
        }
        // Cut by a force stop, or nobody is listening any more.
        if cut && (self.lp.control.stop_level() == StopLevel::Force || !em.alive) {
            return StepOutcome::Stop(self.cut_short(st, rs, em));
        }
        if let Some(error) = &stats.error {
            let verdict = self.model_failed(error, rs.round, false, em);
            return self.overflow_or_error(verdict, rs, em).await;
        }
        if stats.truncated {
            return StepOutcome::Stop(self.truncated(rs, em));
        }
        // A `length` finish short of the cap that was set means the window
        // ran out: the same verdict as an overflow, once per run.
        if !rs.overflow_compacted
            && stopped_early_by_length(stats, rs.gen)
            && self.lp.compact(Reason::Overflow, true, None, &mut rs.guard, em).await
        {
            rs.overflow_compacted = true;
            return StepOutcome::Retry;
        }
        StepOutcome::Continue(())
    }

    /// An interrupted answer: the calls it was building are dropped, and
    /// what it said is kept as a partial turn.
    fn keep_interrupted(&mut self, rs: &RoundState<'_>) {
        let _ = self.lp.engine.take_tool_calls();
        if !rs.full_text.trim().is_empty() {
            let mut m = Message::assistant(&rs.full_text);
            m.finish_reason = Some("interrupted".into());
            m.partial = true;
            self.lp.engine.append(m);
        }
    }

    /// An answer a force stop (or a gone consumer) cut: kept as a partial
    /// turn, and the run's outcome.
    fn cut_short(&mut self, st: &mut RunState, rs: &RoundState<'_>, em: &mut RunEmitter<'_>) -> RunOutcome {
        if !rs.full_text.trim().is_empty() {
            let mut m = Message::assistant(&rs.full_text);
            m.partial = true;
            self.lp.engine.append(m);
        }
        st.set_final(&rs.full_text);
        if !em.alive {
            return RunOutcome::Stopped { soft: false, text_so_far: rs.full_text.clone() };
        }
        em.stopped(StopLevel::Force, rs.full_text.clone(), self.lp.engine.last_stats(), st)
    }

    /// A stream that ended without a finish reason.
    fn truncated(&self, rs: &RoundState<'_>, em: &mut RunEmitter<'_>) -> RunOutcome {
        let verdict = self.model_failed(
            "The response stream ended without a finish reason — the answer was truncated. If two \
agents share one llama.cpp server, start it with interrupt_requests disabled.",
            rs.round,
            true,
            em,
        );
        RunOutcome::ModelError { kind: ModelErrorKind::Truncated, message: verdict.message }
    }

    /// The round's answer: recorded as the run's text, announced, and put in
    /// the history with the calls it asked for.
    fn take_reply(
        &mut self,
        st: &mut RunState,
        rs: &mut RoundState<'_>,
        stats: &RequestStats,
        em: &mut RunEmitter<'_>,
    ) -> ModelReply {
        st.set_final(&rs.full_text);
        self.lp.hooks.emit(
            HookEvent::AfterModelResponse,
            kw! {"text" => rs.full_text, "round_index" => rs.round, "finish_reason" => stats.finish_reason},
        );
        em.emit(StreamEvent::ModelResponse {
            round: rs.round,
            chars: rs.full_text.chars().count() as u64,
            finish_reason: stats.finish_reason.clone(),
        });

        let calls = if self.lp.tools.is_some() {
            rs.transport.extract_calls(&mut *self.lp.engine, &rs.full_text)
        } else {
            Vec::new()
        };
        let mut turn = Message::assistant(&rs.full_text);
        turn.finish_reason = stats.finish_reason.clone();
        if rs.transport == Transport::Native {
            turn.tool_calls = calls.clone();
        }
        self.lp.engine.append(turn);
        // The reply owns the text from here; the buffer is cleared before the
        // next attempt anyway.
        ModelReply { text: std::mem::take(&mut rs.full_text), calls }
    }
}

/// What a failed attempt leads to.
enum Recovery {
    /// Stream again, with this attempt count.
    Again(u32),
    /// The phase is settled: hand this to the round.
    Settled(StepOutcome<bool>),
}

impl<T> StepOutcome<T> {
    /// The phase's value, or its `Retry`/`Stop` carried over to a phase of
    /// another type.
    fn into_value<U>(self) -> Result<T, StepOutcome<U>> {
        match self {
            StepOutcome::Continue(value) => Ok(value),
            StepOutcome::Retry => Err(StepOutcome::Retry),
            StepOutcome::Stop(outcome) => Err(StepOutcome::Stop(outcome)),
        }
    }
}

/// Whether a `length` finish means the context ran out rather than the cap:
/// the answer stopped short of a `max_tokens` that was set, or none was.
pub fn stopped_early_by_length(stats: &crate::engine::RequestStats, gen: &GenParams) -> bool {
    if stats.finish_reason.as_deref() != Some("length") {
        return false;
    }
    let Some(cap) = gen.get("max_tokens").and_then(J::as_u64).filter(|c| *c > 0) else { return true };
    stats.tokens.is_some_and(|t| t < cap)
}
