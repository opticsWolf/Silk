// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The agent loop (SILK_RUST_PLAN §6.2, Python `agent_loop.py`).
//!
//! The only place multi-turn behaviour lives: stream one model answer,
//! parse its tool calls, hand them to the registry (which enforces the
//! role), feed the results back, apply reflection and usage limits, and
//! finish with an optional output validation. The loop never executes a
//! tool (I3): it holds a `dyn ToolRegistry`.
//!
//! Every run ends with `run.result` carrying the wire outcome, then the
//! `after_run` hook exactly once (I2, held by a drop guard so it fires on
//! every exit path, a panic included), then `run.finished` carrying the
//! [`RunOutcome`] (G13).
//!
//! Where the event stream differs from Python's on purpose:
//!
//! * `model.request`, `model.response`, `tool.denied` and `run.finished`
//!   come from the loop itself, not from a monitor hook;
//! * a run that ends on a model error or invalid output still ends with
//!   `run.result` (Python ended it with the error alone, which is G13);
//! * output validation retries spend a round, with a `reflection` event,
//!   instead of happening inside the validator.
//!
//! One round runs as four phases, each returning a `StepOutcome`: prepare the
//! request, take one model answer, run the tools it asked for, and settle an
//! answer that asked for none.

mod config;
mod events;
mod model_call;

use std::panic::AssertUnwindSafe;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use futures::FutureExt;
use serde_json::{json, Map, Value as J};
use silk_wire::{StreamEvent, ToolCall, ToolResult};
use tokio::sync::mpsc;

use crate::calling::Transport;
use crate::compaction::{Compactor, Reason};
use crate::control::{merge_texts, Mode, RunControl, StopLevel};
use crate::decision::DecisionScope;
use crate::engine::{AgentEngine, GenParams, RequestStats};
use crate::hooks::{HookChain, HookEvent, HookOutcome};
use crate::kw;
use crate::limits::{LimitExceeded, LimitKind, UsageLimits};
use crate::message::Message;
use crate::outcome::RunOutcome;
use crate::prefix::PrefixGuard;
use crate::reflection::{correct_schema, is_retryable_tool_error, parse_tool_error, ReflectionConfig};
use crate::role::{RoleGate, RoleSpec};
use crate::tools::{align_results, BatchCtx, SignalBox, ToolRegistry};
use crate::validate::OutputValidator;

pub use self::config::{RetryPolicy, RunIds, RunInput, DEFAULT_MAX_ROUNDS};
use self::events::RunEmitter;
pub use self::events::{EventSink, FnSink, RunEvent};
pub use self::model_call::stopped_early_by_length;
use self::model_call::ModelCaller;

#[derive(Default)]
struct Progress {
    final_text: String,
    rounds: u32,
}

/// Fires `after_run` exactly once: by [`fire`](Self::fire) on the normal
/// path, or on drop, which covers an early return, a dropped future and a
/// panic (I2).
struct AfterRun {
    hooks: Arc<HookChain>,
    control: RunControl,
    progress: Arc<Mutex<Progress>>,
    start: Instant,
    fired: bool,
}

impl AfterRun {
    fn fire(&mut self) -> HookOutcome {
        if std::mem::replace(&mut self.fired, true) {
            return HookOutcome::default();
        }
        self.control.bind_abort(None);
        let (text, rounds) = {
            let p = self.progress.lock().unwrap_or_else(|e| e.into_inner());
            (p.final_text.clone(), p.rounds)
        };
        self.hooks.emit(
            HookEvent::AfterRun,
            kw! {"final_text" => text, "rounds" => rounds, "elapsed_s" => self.start.elapsed().as_secs_f64()},
        )
    }
}

impl Drop for AfterRun {
    fn drop(&mut self) {
        self.fire();
    }
}

/// What one run accumulates.
struct RunState {
    total_tokens: u64,
    tool_calls_made: Vec<J>,
    tool_results_made: Vec<J>,
    progress: Arc<Mutex<Progress>>,
    start: Instant,
}

impl RunState {
    fn final_text(&self) -> String {
        self.progress.lock().unwrap_or_else(|e| e.into_inner()).final_text.clone()
    }

    fn set_final(&self, text: &str) {
        self.progress.lock().unwrap_or_else(|e| e.into_inner()).final_text = text.to_string();
    }

    fn set_rounds(&self, rounds: u32) {
        self.progress.lock().unwrap_or_else(|e| e.into_inner()).rounds = rounds;
    }

    fn rounds(&self) -> u32 {
        self.progress.lock().unwrap_or_else(|e| e.into_inner()).rounds
    }

    /// The run's ending as `run.result`, whatever the outcome.
    fn run_result(&self, outcome: &RunOutcome, s: &RequestStats, limits: &UsageLimits) -> StreamEvent {
        let text = match outcome {
            RunOutcome::Final { .. } | RunOutcome::Stopped { .. } | RunOutcome::RoundsExhausted { .. } => {
                outcome.text().to_string()
            }
            _ => self.final_text(),
        };
        let finish_reason = match outcome {
            RunOutcome::UsageLimit { .. } => "usage_limit".to_string(),
            _ => s.finish_reason.clone().unwrap_or_else(|| "stop".into()),
        };
        let error = match outcome {
            RunOutcome::ModelError { message, .. } => Some(message.clone()),
            RunOutcome::OutputInvalid { last_error, .. } => Some(last_error.clone()),
            _ => None,
        };
        let mut usage = Map::new();
        usage.insert("total_tokens".into(), json!(self.total_tokens));
        usage.insert("elapsed_s".into(), json!(self.start.elapsed().as_secs_f64()));
        usage.extend(limits.snapshot());
        StreamEvent::RunResult {
            text,
            tokens: s.tokens.unwrap_or(self.total_tokens),
            input_tokens: s.input_tokens.unwrap_or(0),
            tps: s.tps.unwrap_or(0.0),
            finish_reason,
            tool_calls: self.tool_calls_made.clone(),
            tool_results: self.tool_results_made.clone(),
            error,
            usage_stats: usage,
            outcome: outcome.wire(),
        }
    }
}

/// What one phase of a round settled: hand its value to the next phase,
/// start the next round, or end the run (SILK_RUST_PLAN §6.2).
enum StepOutcome<T> {
    /// The phase finished; its value is the next phase's input.
    Continue(T),
    /// Nothing else happens this round.
    Retry,
    /// The run is over.
    Stop(RunOutcome),
}

/// The request a prepared round is about to send: what the input-token cap
/// was checked against, recorded once the answer has landed.
struct ModelRequest {
    prompt_tokens: u64,
}

/// One model answer, final: its text and the calls it asked for.
struct ModelReply {
    text: String,
    calls: Vec<ToolCall>,
}

/// What one attempt at the stream did.
enum Attempt {
    /// The answer arrived; `cut` when a cancel stopped it short.
    Complete { cut: bool },
    /// An output-token cap tripped mid-stream.
    OverLimit(LimitExceeded),
    /// The stream failed, after `emitted` deltas.
    Failed { message: String, emitted: u64 },
}

/// What one round carries between its phases, and nothing that outlives it.
struct RoundState<'a> {
    gen: &'a GenParams,
    transport: Transport,
    gate: RoleGate,
    round: u32,
    guard: PrefixGuard,
    reflections: u32,
    output_retries: u32,
    overflow_compacted: bool,
    full_text: String,
}

impl<'a> RoundState<'a> {
    fn new(gen: &'a GenParams, transport: Transport, gate: RoleGate) -> Self {
        RoundState {
            gen,
            transport,
            gate,
            round: 0,
            guard: PrefixGuard::new(),
            reflections: 0,
            output_retries: 0,
            overflow_compacted: false,
            full_text: String::new(),
        }
    }
}

/// Mid-round compaction, as a phase that does not hold the whole loop sees it:
/// the compactor, the engine it rewrites, and the hooks that hear about it,
/// borrowed on their own (N5). The one deliberate invalidation of the prefix
/// (I11) lives here, so every phase that may compact gets it the same way.
struct CompactCtx<'a> {
    compactor: &'a mut Option<Compactor>,
    engine: &'a mut dyn AgentEngine,
    hooks: &'a HookChain,
}

impl CompactCtx<'_> {
    /// Compact if the compactor agrees; whether the history changed.
    async fn compact(
        &mut self,
        reason: Reason,
        force: bool,
        focus: Option<&str>,
        guard: &mut PrefixGuard,
        em: &mut RunEmitter<'_>,
    ) -> bool {
        let Some(compactor) = self.compactor.as_mut() else { return false };
        let Some(report) = compactor.maybe_compact(&mut *self.engine, reason, force, focus).await else {
            return false;
        };
        // The one deliberate invalidation of the prefix (I11).
        guard.note_compaction();
        em.hook_notes(self.hooks.emit(
            HookEvent::AfterCompaction,
            kw! {
                "reason" => reason.as_str(),
                "turns_dropped" => report.turns_dropped,
                "tokens_before" => report.tokens_before,
                "tokens_after" => report.tokens_after,
                "summary_ref" => report.summary_ref,
            },
        ));
        em.compaction(reason, report);
        true
    }
}

pub struct AgentLoop {
    pub engine: Box<dyn AgentEngine>,
    pub tools: Option<Arc<dyn ToolRegistry>>,
    pub role: RoleSpec,
    pub hooks: Arc<HookChain>,
    pub limits: Arc<UsageLimits>,
    pub control: RunControl,
    pub decisions: DecisionScope,
    pub compactor: Option<Compactor>,
    pub validator: Option<OutputValidator>,
    pub reflection: ReflectionConfig,
    pub max_rounds: u32,
    /// Whether a message queued during the run is answered before it ends. Off,
    /// queued messages stay in the control for whoever started the run.
    pub follow_ups: bool,
    pub retry: RetryPolicy,
    pub ids: RunIds,
    pub signals: SignalBox,
}

impl AgentLoop {
    /// Run on a task of its own; events arrive on the receiver. Dropping
    /// the receiver ends the run as a force stop, and `after_run` still
    /// fires once.
    pub fn spawn(
        mut self,
        input: RunInput,
    ) -> (tokio::task::JoinHandle<(AgentLoop, RunOutcome)>, mpsc::UnboundedReceiver<RunEvent>) {
        let (tx, rx) = mpsc::unbounded_channel();
        let handle = tokio::spawn(async move {
            let mut tx = tx;
            let outcome = self.run(input, &mut tx).await;
            (self, outcome)
        });
        (handle, rx)
    }

    /// One run: events to `sink`, the outcome back.
    pub async fn run(&mut self, input: RunInput, sink: &mut dyn EventSink) -> RunOutcome {
        let start = Instant::now();
        let progress = Arc::new(Mutex::new(Progress::default()));
        let mut after_run = AfterRun {
            hooks: self.hooks.clone(),
            control: self.control.clone(),
            progress: progress.clone(),
            start,
            fired: false,
        };
        let mut em = RunEmitter::new(sink);
        let mut st = RunState {
            total_tokens: 0,
            tool_calls_made: Vec::new(),
            tool_results_made: Vec::new(),
            progress,
            start,
        };

        if let Some(text) = input.text.as_deref().filter(|t| !t.is_empty()) {
            self.engine.append(Message::user(text));
        }
        let input_tokens = self.engine.count_prompt_tokens().await.ok();
        let model = self.engine.model_name();
        em.emit(StreamEvent::RunStart {
            model: (!model.is_empty()).then_some(model),
            settings: input.gen.clone(),
            input_tokens,
            system_prompt: self.engine.system_prompt().filter(|s| !s.is_empty()),
            context_length: self.engine.context_length(),
        });
        em.hook_notes(
            self.hooks.emit(HookEvent::BeforeRun, kw! {"user_input" => input.text, "settings" => input.gen}),
        );

        let outcome = match self.unpriceable_cost_cap() {
            Some(message) => {
                em.emit(StreamEvent::UsageLimit {
                    limit_type: "cost".into(),
                    scope: "own".into(),
                    limit_value: self.limits.caps.cost.unwrap_or(0.0),
                    current_value: 0.0,
                });
                em.error(message, "usage_limits", false, "");
                RunOutcome::UsageLimit { limit: LimitKind::Cost }
            }
            None => {
                let mut outcome = self.rounds(&input.gen, &mut em, &mut st).await;
                while matches!(outcome, RunOutcome::Final { .. }) && self.take_follow_up(&mut em) {
                    outcome = self.rounds(&input.gen, &mut em, &mut st).await;
                }
                outcome
            }
        };

        em.emit(st.run_result(&outcome, self.engine.last_stats(), &self.limits));
        em.hook_notes(after_run.fire());
        em.emit(StreamEvent::RunFinished {
            rounds: st.rounds(),
            elapsed_s: start.elapsed().as_secs_f64(),
            chars: outcome.text().chars().count() as u64,
            ending: serde_json::to_value(&outcome).unwrap_or(J::Null),
        });
        outcome
    }

    /// A cost cap that cannot bind is refused before anything is spent
    /// (D88): a ceiling that silently cannot bind reads exactly like one
    /// that is not being approached.
    fn unpriceable_cost_cap(&self) -> Option<String> {
        let cap = self.limits.caps.cost.filter(|c| *c > 0.0)?;
        if self.engine.can_price() {
            return None;
        }
        Some(format!(
            "This run sets a cost limit of {}, but the model does not quote a price, so the limit cannot be \
measured against anything. Remove the cost limit, or use an endpoint that advertises pricing. A local model \
has no price to quote -- and no bill either.",
            crate::limits::format_cost(cap)
        ))
    }

    fn halted(&self) -> Option<StopLevel> {
        let level = self.control.stop_level();
        (level > StopLevel::None).then_some(level)
    }

    /// Compact if the compactor agrees; whether the history changed.
    async fn compact(
        &mut self,
        reason: Reason,
        force: bool,
        focus: Option<&str>,
        guard: &mut PrefixGuard,
        em: &mut RunEmitter<'_>,
    ) -> bool {
        let mut ctx = self.compact_ctx();
        ctx.compact(reason, force, focus, guard, em).await
    }

    /// This loop's compaction parts, borrowed separately so the phases that do
    /// not hold it can compact too (N5).
    fn compact_ctx(&mut self) -> CompactCtx<'_> {
        CompactCtx { compactor: &mut self.compactor, engine: &mut *self.engine, hooks: &self.hooks }
    }

    fn take_steering(&mut self, em: &mut RunEmitter<'_>) {
        if !self.control.has_steering() {
            return;
        }
        let items = self.control.take_steering();
        let text = merge_texts(&items);
        if text.is_empty() {
            return;
        }
        let interrupted = items.iter().any(|i| i.mode == Mode::Interrupt);
        self.engine.append(Message::user(&text));
        em.emit(StreamEvent::Steered {
            text,
            mode: if interrupted { "interrupt" } else { "steer" }.into(),
            interrupted,
        });
    }

    /// The messages that waited for the answer, as the next thing the person
    /// says; `false` when there are none and the run is over.
    fn take_follow_up(&mut self, em: &mut RunEmitter<'_>) -> bool {
        if !self.follow_ups || !em.alive || self.halted().is_some() {
            return false;
        }
        let text = merge_texts(&self.control.next_or_end());
        if text.is_empty() {
            return false;
        }
        self.engine.append(Message::user(&text));
        em.emit(StreamEvent::Steered { text, mode: Mode::Queue.as_str().into(), interrupted: false });
        true
    }

    /// One round, four phases: prepare the request, take one model answer,
    /// run the tools it asked for, and settle an answer that asked for no
    /// more. Each phase returns a `StepOutcome`: `Retry` starts the next
    /// round, `Stop` ends the run.
    async fn rounds(&mut self, gen: &GenParams, em: &mut RunEmitter<'_>, st: &mut RunState) -> RunOutcome {
        let transport = Transport::select(&*self.engine, self.tools.is_some());
        let max_rounds = self.role.max_rounds.unwrap_or(self.max_rounds);
        let mut rs = RoundState::new(gen, transport, self.role.gate());

        for round in 0..max_rounds {
            rs.round = round;
            let req = match self.prepare_round(st, &mut rs, em).await {
                StepOutcome::Continue(req) => req,
                StepOutcome::Retry => continue,
                StepOutcome::Stop(outcome) => return outcome,
            };
            let mut caller = ModelCaller {
                engine: &mut *self.engine,
                has_tools: self.tools.is_some(),
                hooks: &self.hooks,
                limits: &self.limits,
                control: &self.control,
                retry: &self.retry,
                compactor: &mut self.compactor,
            };
            let reply = match caller.call_model(st, &mut rs, req, em).await {
                StepOutcome::Continue(reply) => reply,
                StepOutcome::Retry => continue,
                StepOutcome::Stop(outcome) => return outcome,
            };
            // An answer that asked for nothing is the last word, unless
            // validation sends it back for one more round.
            if reply.calls.is_empty() {
                let reply = match self.settle_round(&mut rs, reply, em).await {
                    StepOutcome::Continue(reply) => reply,
                    StepOutcome::Retry => continue,
                    StepOutcome::Stop(outcome) => return outcome,
                };
                em.final_result(self.engine.last_stats(), &reply.text, st);
                return RunOutcome::Final { text: reply.text };
            }
            // The model asked for work: run it. `run_tools` is the round's
            // last phase, so either of its verdicts starts the next round.
            if let StepOutcome::Stop(outcome) = self.run_tools(st, &mut rs, reply.calls, em).await {
                return outcome;
            }
        }

        // Out of rounds with the model still calling tools. There is a last
        // text, which is why this read as a clean finish (G13).
        em.error(
            format!("max_rounds ({max_rounds}) reached without a final answer."),
            "agent_loop",
            true,
            "",
        );
        let text = st.final_text();
        em.final_result(self.engine.last_stats(), &text, st);
        RunOutcome::RoundsExhausted { text_so_far: text, rounds: st.rounds() }
    }

    /// Phase one: everything a request has to be clear of before it goes
    /// out — a person's stop or steer, context pressure, the usage caps, and
    /// the prefix watch (I9, I11).
    async fn prepare_round(
        &mut self,
        st: &mut RunState,
        rs: &mut RoundState<'_>,
        em: &mut RunEmitter<'_>,
    ) -> StepOutcome<ModelRequest> {
        if !em.alive {
            return StepOutcome::Stop(RunOutcome::Stopped { soft: false, text_so_far: st.final_text() });
        }
        // The person's turn: a stop ends the run before the next action; a
        // steer joins it. Not before the first request: that one is the run.
        if rs.round > 0 {
            if let Some(level) = self.halted() {
                return StepOutcome::Stop(em.stopped(level, st.final_text(), self.engine.last_stats(), st));
            }
        }
        self.take_steering(em);

        // Context pressure, before the request rather than after it fails
        // (D24); or the model asked for it last round.
        let requested = self.signals.lock().unwrap_or_else(|e| e.into_inner()).compaction.take();
        match requested {
            Some(focus) => {
                let focus = (!focus.is_empty()).then_some(focus);
                self.compact(Reason::Manual, true, focus.as_deref(), &mut rs.guard, em).await;
            }
            None => {
                self.compact(Reason::Pressure, false, None, &mut rs.guard, em).await;
            }
        }

        // Usage gates, separately, so each names its own cap (G7).
        if let Err(e) = self.limits.check(LimitKind::Request, 1.0) {
            return StepOutcome::Stop(em.budget_stop(e));
        }
        let prompt_tokens = self.engine.count_prompt_tokens().await.unwrap_or(0);
        if let Err(e) = self.limits.check(LimitKind::InputTokens, prompt_tokens as f64) {
            return StepOutcome::Stop(em.budget_stop(e));
        }
        if let Err(e) = self.limits.check(LimitKind::Cost, 0.0) {
            return StepOutcome::Stop(em.budget_stop(e));
        }

        st.set_rounds(rs.round + 1);
        let schemas = self.tools.as_ref().map(|t| t.schemas(&rs.gate)).unwrap_or_default();
        if rs.transport == Transport::Native {
            self.engine.set_tool_schemas(&schemas);
        }
        let system = self.engine.system_prompt().unwrap_or_default();
        if let Some(b) = rs.guard.observe(self.engine.history(), &system, &schemas) {
            em.emit(StreamEvent::PrefixChanged {
                kind: b.kind.as_str().into(),
                request_index: b.request_index,
                position: b.position,
                detail: b.detail,
            });
        }
        em.hook_notes(self.hooks.emit(HookEvent::BeforeModelRequest, kw! {"round_index" => rs.round}));
        em.emit(StreamEvent::ModelRequest { round: rs.round });
        StepOutcome::Continue(ModelRequest { prompt_tokens })
    }

    /// Phase three: hand the batch to the registry and put its results back
    /// in the history (I1, I3). Every result goes in the normal slot, and at
    /// most one reflection nudge per round follows, never for a final denial.
    async fn run_tools(
        &mut self,
        st: &mut RunState,
        rs: &mut RoundState<'_>,
        calls: Vec<ToolCall>,
        em: &mut RunEmitter<'_>,
    ) -> StepOutcome<Vec<ToolResult>> {
        let Some(tools) = self.tools.clone() else {
            // Unreachable: `calls` is only non-empty when tools are
            // registered, and the loop only runs a batch it was given.
            return StepOutcome::Continue(Vec::new());
        };
        if let Some(level) = self.halted() {
            // Work was left: calls the model asked for that will not run.
            return StepOutcome::Stop(em.stopped(level, st.final_text(), self.engine.last_stats(), st));
        }
        // The whole batch is claimed before any of it runs: the budget may be
        // shared with sibling workers (D52.4).
        if let Err(e) = self.limits.reserve(LimitKind::ToolCalls, calls.len() as f64) {
            return StepOutcome::Stop(em.budget_stop(e));
        }
        for c in &calls {
            em.emit(StreamEvent::ToolCall {
                tool_name: c.tool_name.clone(),
                tool_args: c.tool_args.clone(),
                call_id: c.call_id.clone(),
            });
        }
        let results = self.execute(&tools, &calls, &rs.gate, em).await;

        let mut notes: Vec<String> = Vec::new();
        for res in &results {
            let (is_error, message) = parse_tool_error(&res.result);
            let is_error = is_error || res.error;
            let message =
                if message.is_empty() { res.error_message.clone().unwrap_or_default() } else { message };
            if crate::reflection::error_type(&res.result).as_deref() == Some("role_denied") {
                em.emit(StreamEvent::ToolDenied {
                    tool_name: res.tool_name.clone(),
                    reason: "role_denied".into(),
                });
            }
            em.emit(StreamEvent::ToolResult {
                tool_name: res.tool_name.clone(),
                result: res.result.clone(),
                call_id: res.call_id.clone(),
                error: is_error,
                error_message: is_error.then(|| message.clone()),
            });
            rs.transport.append_tool_result(&mut *self.engine, &res.tool_name, &res.call_id, &res.result);
            st.tool_calls_made.push(json!({"name": res.tool_name}));
            st.tool_results_made.push(json!({"name": res.tool_name, "result": res.result}));
            if is_error && is_retryable_tool_error(&res.result) {
                let mut note = if message.is_empty() { "tool error".to_string() } else { message };
                if let Some(schema) = correct_schema(&res.result) {
                    note.push_str(&format!("\nCorrect schema:\n{schema}"));
                }
                notes.push(format!("{}: {note}", res.tool_name));
            }
        }
        let park = self.signals.lock().unwrap_or_else(|e| e.into_inner()).park.take();
        if let Some(plan) = park {
            return StepOutcome::Stop(RunOutcome::SignoffParked { plan });
        }
        if !notes.is_empty() && rs.reflections < self.reflection.max_retries {
            em.reflection(rs.reflections, self.reflection.max_retries, "tool_validation", notes.join("; "));
            let nudge = format!("{}\n\n{}", self.reflection.tool_error_prompt, notes.join("\n"));
            rs.transport.append_nudge(&mut *self.engine, &nudge);
            rs.reflections += 1;
        }
        StepOutcome::Continue(results)
    }

    /// Phase four: the answer asked for no tools. A waiting steer means it
    /// is not the last word; otherwise it is validated, and a rejected answer
    /// is nudged into one more round while its retries last.
    async fn settle_round(
        &mut self,
        rs: &mut RoundState<'_>,
        reply: ModelReply,
        em: &mut RunEmitter<'_>,
    ) -> StepOutcome<ModelReply> {
        // Answered, and asked for nothing more. Unless a steer is waiting:
        // then the answer is not the last word.
        if self.control.has_steering() && self.control.stop_level() == StopLevel::None {
            return StepOutcome::Retry;
        }
        let Some(validator) = &self.validator else { return StepOutcome::Continue(reply) };
        match validator.validate(&reply.text) {
            Ok(_) => StepOutcome::Continue(reply),
            Err(e) if rs.output_retries < self.reflection.max_output_retries => {
                em.reflection(
                    rs.output_retries,
                    self.reflection.max_output_retries,
                    "output_validation",
                    e.clone(),
                );
                let nudge = format!("{}\n\nError: {e}", self.reflection.output_error_prompt);
                rs.transport.append_nudge(&mut *self.engine, &nudge);
                rs.output_retries += 1;
                StepOutcome::Retry
            }
            Err(e) => {
                em.hook_notes(self.hooks.emit(HookEvent::OnOutputValidateError, kw! {"error" => e}));
                em.error(format!("Output validation failed: {e}"), "output_validation", false, "");
                StepOutcome::Stop(RunOutcome::OutputInvalid {
                    attempts: rs.output_retries + 1,
                    last_error: e,
                })
            }
        }
    }

    /// Hand the batch to the registry, put its decision events on the
    /// stream while it runs, and hold it to I1 whatever it returns.
    async fn execute(
        &self,
        tools: &Arc<dyn ToolRegistry>,
        calls: &[ToolCall],
        gate: &RoleGate,
        em: &mut RunEmitter<'_>,
    ) -> Vec<ToolResult> {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let ctx = BatchCtx {
            run_id: self.ids.run_id.0.clone(),
            role: gate.clone(),
            control: self.control.clone(),
            decisions: self.decisions.clone(),
            hooks: self.hooks.clone(),
            events: tx,
            signals: self.signals.clone(),
        };
        let batch = AssertUnwindSafe(tools.execute_batch(calls.to_vec(), &ctx)).catch_unwind();
        tokio::pin!(batch);
        let outcome = loop {
            tokio::select! {
                biased;
                Some(ev) = rx.recv() => em.emit(ev),
                r = &mut batch => break r,
            }
        };
        while let Ok(ev) = rx.try_recv() {
            em.emit(ev);
        }
        let results = outcome.unwrap_or_else(|_| {
            calls
                .iter()
                .map(|c| {
                    ToolResult::failed(
                        c,
                        json!({"error": "The tool registry failed while running this batch.", "error_type": "registry_panic"})
                            .to_string(),
                    )
                })
                .collect()
        });
        align_results(calls, results)
    }
}

impl std::fmt::Debug for AgentLoop {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AgentLoop")
            .field("role", &self.role.name)
            .field("max_rounds", &self.max_rounds)
            .field("ids", &self.ids)
            .finish_non_exhaustive()
    }
}
