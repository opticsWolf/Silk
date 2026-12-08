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

use std::panic::AssertUnwindSafe;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use futures::{FutureExt, StreamExt};
use serde_json::{json, Map, Value as J};
use silk_wire::{Envelope, RunId, StreamEvent, ToolCall, ToolResult, WireEvent};
use tokio::sync::mpsc;

use crate::calling::Transport;
use crate::compaction::{Compactor, Reason};
use crate::control::{merge_texts, Mode, RunControl, StopLevel};
use crate::decision::DecisionScope;
use crate::engine::{AgentEngine, CancelToken, GenParams};
use crate::hooks::{HookChain, HookEvent};
use crate::kw;
use crate::limits::{LimitExceeded, LimitKind, UsageLimits};
use crate::message::Message;
use crate::model_errors::{classify_model_error, ModelErrorClass, ModelErrorKind};
use crate::outcome::RunOutcome;
use crate::prefix::PrefixGuard;
use crate::reflection::{correct_schema, is_retryable_tool_error, parse_tool_error, ReflectionConfig};
use crate::role::{RoleGate, RoleSpec};
use crate::tools::{align_results, BatchCtx, SignalBox, ToolRegistry};
use crate::validate::OutputValidator;

/// Model requests per run, unless the role says otherwise.
pub const DEFAULT_MAX_ROUNDS: u32 = 16;

/// Who a run's events belong to (the envelope).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RunIds {
    pub run_id: RunId,
    pub agent: String,
    pub agent_id: String,
    pub worker: Option<String>,
}

/// One event as the loop emits it: numbered per run, gap-free.
#[derive(Clone, Debug, PartialEq)]
pub struct RunEvent {
    pub seq: u64,
    pub ts: f64,
    pub event: StreamEvent,
}

impl RunEvent {
    pub fn kind(&self) -> &'static str {
        self.event.kind()
    }

    pub fn to_wire(&self, ids: &RunIds) -> WireEvent {
        self.event.to_wire(
            self.ts,
            Envelope {
                run_id: ids.run_id.clone(),
                seq: self.seq,
                agent: ids.agent.clone(),
                agent_id: ids.agent_id.clone(),
                worker: ids.worker.clone(),
            },
        )
    }
}

/// Where a run's events go. `false` means the consumer is gone: the run
/// ends as a force stop.
pub trait EventSink: Send {
    fn emit(&mut self, event: RunEvent) -> bool;
}

impl EventSink for Vec<RunEvent> {
    fn emit(&mut self, event: RunEvent) -> bool {
        self.push(event);
        true
    }
}

impl EventSink for mpsc::UnboundedSender<RunEvent> {
    fn emit(&mut self, event: RunEvent) -> bool {
        self.send(event).is_ok()
    }
}

/// A sink from a closure.
pub struct FnSink<F>(pub F);

impl<F: FnMut(&RunEvent) -> bool + Send> EventSink for FnSink<F> {
    fn emit(&mut self, event: RunEvent) -> bool {
        (self.0)(&event)
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct RunInput {
    pub text: Option<String>,
    pub gen: GenParams,
}

impl RunInput {
    pub fn text(text: impl Into<String>) -> Self {
        RunInput { text: Some(text.into()), gen: GenParams::new() }
    }
}

/// Transient model failures (429, 5xx, timeouts) are asked again, after
/// 1 s, 2 s, 4 s with up to 25 % jitter. Retries spend no round (D87).
#[derive(Clone, Debug, PartialEq)]
pub struct RetryPolicy {
    pub retries: u32,
    pub base: Duration,
    pub jitter: f64,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        RetryPolicy { retries: 3, base: Duration::from_secs(1), jitter: 0.25 }
    }
}

impl RetryPolicy {
    fn delay(&self, attempt: u32) -> Duration {
        let base = self.base.mul_f64(2f64.powi(attempt as i32));
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.subsec_nanos());
        let r = f64::from(nanos % 1000) / 1000.0;
        base.mul_f64(1.0 + self.jitter * r)
    }
}

fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

struct Emitter<'a> {
    sink: &'a mut dyn EventSink,
    seq: u64,
    alive: bool,
}

impl Emitter<'_> {
    fn emit(&mut self, event: StreamEvent) {
        if !self.alive {
            return;
        }
        let seq = self.seq;
        self.seq += 1;
        self.alive = self.sink.emit(RunEvent { seq, ts: now(), event });
    }
}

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
    fn fire(&mut self) {
        if std::mem::replace(&mut self.fired, true) {
            return;
        }
        self.control.bind_abort(None);
        let (text, rounds) = {
            let p = self.progress.lock().unwrap_or_else(|e| e.into_inner());
            (p.final_text.clone(), p.rounds)
        };
        self.hooks.emit(
            HookEvent::AfterRun,
            kw! {"final_text" => text, "rounds" => rounds, "elapsed_s" => self.start.elapsed().as_secs_f64()},
        );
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
    pub retry: RetryPolicy,
    pub ids: RunIds,
    pub signals: SignalBox,
}

impl AgentLoop {
    pub fn new(engine: Box<dyn AgentEngine>) -> Self {
        AgentLoop {
            engine,
            tools: None,
            role: RoleSpec::default(),
            hooks: Arc::new(HookChain::new()),
            limits: Arc::new(UsageLimits::unlimited()),
            control: RunControl::default(),
            decisions: DecisionScope::none(),
            compactor: None,
            validator: None,
            reflection: ReflectionConfig::default(),
            max_rounds: DEFAULT_MAX_ROUNDS,
            retry: RetryPolicy::default(),
            ids: RunIds::default(),
            signals: SignalBox::default(),
        }
    }

    pub fn tools(mut self, tools: Arc<dyn ToolRegistry>) -> Self {
        self.tools = Some(tools);
        self
    }
    pub fn role(mut self, role: RoleSpec) -> Self {
        self.role = role;
        self
    }
    pub fn hooks(mut self, hooks: HookChain) -> Self {
        self.hooks = Arc::new(hooks);
        self
    }
    pub fn limits(mut self, limits: Arc<UsageLimits>) -> Self {
        self.limits = limits;
        self
    }
    pub fn control(mut self, control: RunControl) -> Self {
        self.control = control;
        self
    }
    pub fn decisions(mut self, decisions: DecisionScope) -> Self {
        self.decisions = decisions;
        self
    }
    pub fn compactor(mut self, compactor: Compactor) -> Self {
        self.compactor = Some(compactor);
        self
    }
    pub fn validator(mut self, validator: OutputValidator) -> Self {
        self.validator = Some(validator);
        self
    }
    pub fn reflection(mut self, reflection: ReflectionConfig) -> Self {
        self.reflection = reflection;
        self
    }
    pub fn max_rounds(mut self, n: u32) -> Self {
        self.max_rounds = n;
        self
    }
    pub fn retry(mut self, retry: RetryPolicy) -> Self {
        self.retry = retry;
        self
    }
    pub fn ids(mut self, ids: RunIds) -> Self {
        self.ids = ids;
        self
    }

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
        let mut em = Emitter { sink, seq: 0, alive: true };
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
        self.hooks.emit(HookEvent::BeforeRun, kw! {"user_input" => input.text, "settings" => input.gen});

        let outcome = match self.unpriceable_cost_cap() {
            Some(message) => {
                em.emit(StreamEvent::UsageLimit {
                    limit_type: "cost".into(),
                    scope: "own".into(),
                    limit_value: self.limits.caps.cost.unwrap_or(0.0),
                    current_value: 0.0,
                });
                em.emit(StreamEvent::Error {
                    error: message,
                    context: "usage_limits".into(),
                    recoverable: false,
                    kind: String::new(),
                });
                RunOutcome::UsageLimit { limit: LimitKind::Cost }
            }
            None => self.rounds(&input.gen, &mut em, &mut st).await,
        };

        em.emit(self.run_result(&outcome, &st));
        after_run.fire();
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

    fn stopped(&self, level: StopLevel, text: String, em: &mut Emitter<'_>, st: &RunState) -> RunOutcome {
        em.emit(self.final_result(&text, st));
        RunOutcome::Stopped { soft: level == StopLevel::Soft, text_so_far: text }
    }

    fn final_result(&self, text: &str, st: &RunState) -> StreamEvent {
        let s = self.engine.last_stats();
        StreamEvent::FinalResult {
            text: text.to_string(),
            tokens: s.tokens.unwrap_or(st.total_tokens),
            input_tokens: s.input_tokens.unwrap_or(0),
            tps: s.tps.unwrap_or(0.0),
            finish_reason: s.finish_reason.clone().unwrap_or_else(|| "stop".into()),
            error: None,
        }
    }

    fn run_result(&self, outcome: &RunOutcome, st: &RunState) -> StreamEvent {
        let s = self.engine.last_stats();
        let text = match outcome {
            RunOutcome::Final { .. } | RunOutcome::Stopped { .. } | RunOutcome::RoundsExhausted { .. } => {
                outcome.text().to_string()
            }
            _ => st.final_text(),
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
        usage.insert("total_tokens".into(), json!(st.total_tokens));
        usage.insert("elapsed_s".into(), json!(st.start.elapsed().as_secs_f64()));
        usage.extend(self.limits.snapshot());
        StreamEvent::RunResult {
            text,
            tokens: s.tokens.unwrap_or(st.total_tokens),
            input_tokens: s.input_tokens.unwrap_or(0),
            tps: s.tps.unwrap_or(0.0),
            finish_reason,
            tool_calls: st.tool_calls_made.clone(),
            tool_results: st.tool_results_made.clone(),
            error,
            usage_stats: usage,
            outcome: outcome.wire(),
        }
    }

    fn budget_stop(e: LimitExceeded, em: &mut Emitter<'_>) -> RunOutcome {
        em.emit(StreamEvent::UsageLimit {
            limit_type: e.kind.as_str().into(),
            scope: e.scope.as_str().into(),
            limit_value: e.limit,
            current_value: e.used,
        });
        em.emit(StreamEvent::Error {
            error: e.message,
            context: "usage_limits".into(),
            recoverable: false,
            kind: String::new(),
        });
        RunOutcome::UsageLimit { limit: e.kind }
    }

    fn model_failed(
        &self,
        message: &str,
        round: u32,
        truncated: bool,
        em: &mut Emitter<'_>,
    ) -> ModelErrorClass {
        let v = classify_model_error(message, truncated);
        self.hooks.emit(
            HookEvent::OnModelRequestError,
            kw! {"error" => v.message, "kind" => v.kind.as_str(), "round_index" => round},
        );
        em.emit(StreamEvent::Error {
            error: v.message.clone(),
            context: "stream_response".into(),
            recoverable: v.is_retryable(),
            kind: v.kind.as_str().into(),
        });
        v
    }

    /// Compact if the compactor agrees; whether the history changed.
    async fn compact(
        &mut self,
        reason: Reason,
        force: bool,
        focus: Option<&str>,
        guard: &mut PrefixGuard,
        em: &mut Emitter<'_>,
    ) -> bool {
        let Some(compactor) = self.compactor.as_mut() else { return false };
        let Some(report) = compactor.maybe_compact(&mut *self.engine, reason, force, focus).await else {
            return false;
        };
        // The one deliberate invalidation of the prefix (I11).
        guard.note_compaction();
        self.hooks.emit(
            HookEvent::AfterCompaction,
            kw! {
                "reason" => reason.as_str(),
                "turns_dropped" => report.turns_dropped,
                "tokens_before" => report.tokens_before,
                "tokens_after" => report.tokens_after,
                "summary_ref" => report.summary_ref,
            },
        );
        em.emit(StreamEvent::Compaction {
            turns_dropped: report.turns_dropped,
            tokens_before: report.tokens_before,
            tokens_after: report.tokens_after,
            prefill_tokens: report.prefill_tokens,
            summary_ref: report.summary_ref,
            reason: reason.as_str().into(),
        });
        true
    }

    fn take_steering(&mut self, em: &mut Emitter<'_>) {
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

    /// One round, four phases: prepare the request, take one model answer,
    /// run the tools it asked for, and settle an answer that asked for no
    /// more. Each phase returns a `StepOutcome`: `Retry` starts the next
    /// round, `Stop` ends the run.
    async fn rounds(&mut self, gen: &GenParams, em: &mut Emitter<'_>, st: &mut RunState) -> RunOutcome {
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
            let reply = match self.call_model(st, &mut rs, req, em).await {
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
                em.emit(self.final_result(&reply.text, st));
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
        em.emit(StreamEvent::Error {
            error: format!("max_rounds ({max_rounds}) reached without a final answer."),
            context: "agent_loop".into(),
            recoverable: true,
            kind: String::new(),
        });
        let text = st.final_text();
        em.emit(self.final_result(&text, st));
        RunOutcome::RoundsExhausted { text_so_far: text, rounds: st.rounds() }
    }

    /// Phase one: everything a request has to be clear of before it goes
    /// out — a person's stop or steer, context pressure, the usage caps, and
    /// the prefix watch (I9, I11).
    async fn prepare_round(
        &mut self,
        st: &mut RunState,
        rs: &mut RoundState<'_>,
        em: &mut Emitter<'_>,
    ) -> StepOutcome<ModelRequest> {
        if !em.alive {
            return StepOutcome::Stop(RunOutcome::Stopped { soft: false, text_so_far: st.final_text() });
        }
        // The person's turn: a stop ends the run before the next action; a
        // steer joins it. Not before the first request: that one is the run.
        if rs.round > 0 {
            if let Some(level) = self.halted() {
                return StepOutcome::Stop(self.stopped(level, st.final_text(), em, st));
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
            return StepOutcome::Stop(Self::budget_stop(e, em));
        }
        let prompt_tokens = self.engine.count_prompt_tokens().await.unwrap_or(0);
        if let Err(e) = self.limits.check(LimitKind::InputTokens, prompt_tokens as f64) {
            return StepOutcome::Stop(Self::budget_stop(e, em));
        }
        if let Err(e) = self.limits.check(LimitKind::Cost, 0.0) {
            return StepOutcome::Stop(Self::budget_stop(e, em));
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
        self.hooks.emit(HookEvent::BeforeModelRequest, kw! {"round_index" => rs.round});
        em.emit(StreamEvent::ModelRequest { round: rs.round });
        StepOutcome::Continue(ModelRequest { prompt_tokens })
    }

    /// One attempt at the stream, its deltas going out as they land. A
    /// request counts as soon as it is sent (a transient retry counts too, as
    /// Python's engine counts), and every delta is held against the output
    /// cap before it is shown.
    async fn stream_attempt(
        &mut self,
        st: &mut RunState,
        rs: &mut RoundState<'_>,
        em: &mut Emitter<'_>,
    ) -> Attempt {
        if let Err(e) = self.limits.reserve(LimitKind::Request, 1.0) {
            return Attempt::OverLimit(e);
        }
        rs.full_text.clear();
        let cancel = CancelToken::new();
        self.control.bind_abort(Some(cancel.clone()));
        let mut emitted = 0u64;
        let mut failed: Option<String> = None;
        let mut over: Option<LimitExceeded> = None;
        {
            let mut stream = self.engine.stream_response(rs.gen, cancel.clone());
            while let Some(item) = stream.next().await {
                match item {
                    Ok(delta) => {
                        if let Err(e) = self.limits.reserve(LimitKind::OutputTokens, 1.0) {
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
        self.control.bind_abort(None);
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
    async fn call_model(
        &mut self,
        st: &mut RunState,
        rs: &mut RoundState<'_>,
        req: ModelRequest,
        em: &mut Emitter<'_>,
    ) -> StepOutcome<ModelReply> {
        let mut attempt = 0u32;
        let cut = loop {
            match self.stream_attempt(st, rs, em).await {
                Attempt::OverLimit(e) => return StepOutcome::Stop(Self::budget_stop(e, em)),
                Attempt::Complete { cut } => break cut,
                Attempt::Failed { message, emitted } => {
                    let verdict = self.model_failed(&message, rs.round, false, em);
                    if verdict.is_retryable() && emitted == 0 && attempt < self.retry.retries {
                        let delay = self.retry.delay(attempt);
                        let control = self.control.clone();
                        tokio::select! {
                            _ = tokio::time::sleep(delay) => {}
                            _ = control.stopped() => {}
                        }
                        if let Some(level) = self.halted() {
                            return StepOutcome::Stop(self.stopped(level, st.final_text(), em, st));
                        }
                        attempt += 1;
                        continue;
                    }
                    if emitted == 0 && !verdict.is_overflow() {
                        let from = self.engine.model_name();
                        if let Some(to) = self.engine.advance_model() {
                            let (position, chain_length) = self.engine.chain_position();
                            em.emit(StreamEvent::ModelSwitch {
                                from_model: from,
                                to_model: to,
                                position,
                                chain_length,
                                kind: verdict.kind.as_str().into(),
                                error: verdict.message.clone(),
                            });
                            attempt = 0;
                            continue;
                        }
                    }
                    // Only a classified overflow is answered with a
                    // compaction, once per run (D40).
                    if verdict.is_overflow()
                        && !rs.overflow_compacted
                        && self.compact(Reason::Overflow, true, None, &mut rs.guard, em).await
                    {
                        rs.overflow_compacted = true;
                        return StepOutcome::Retry;
                    }
                    return StepOutcome::Stop(RunOutcome::ModelError {
                        kind: verdict.kind,
                        message: verdict.message,
                    });
                }
            }
        };

        self.limits.record(LimitKind::InputTokens, req.prompt_tokens as f64);
        let stats = self.engine.last_stats().clone();
        if let Some(cost) = stats.cost {
            self.limits.record(LimitKind::Cost, cost);
            em.emit(StreamEvent::CostUpdate { cost: self.limits.usage().cost, currency: String::new() });
        }
        self.hooks.emit(
            HookEvent::AfterModelRequest,
            kw! {
                "round_index" => rs.round,
                "ok" => stats.error.is_none() && !stats.truncated,
                "finish_reason" => stats.finish_reason,
            },
        );

        // Interrupted mid-answer: what was said stays said, the calls it was
        // building are dropped, and the next round takes the message.
        if self.control.interrupt_pending() && self.control.stop_level() == StopLevel::None {
            let _ = self.engine.take_tool_calls();
            if !rs.full_text.trim().is_empty() {
                let mut m = Message::assistant(&rs.full_text);
                m.finish_reason = Some("interrupted".into());
                m.partial = true;
                self.engine.append(m);
            }
            return StepOutcome::Retry;
        }
        // Cut by a force stop, or nobody is listening any more.
        if cut && (self.control.stop_level() == StopLevel::Force || !em.alive) {
            if !rs.full_text.trim().is_empty() {
                let mut m = Message::assistant(&rs.full_text);
                m.partial = true;
                self.engine.append(m);
            }
            st.set_final(&rs.full_text);
            if !em.alive {
                return StepOutcome::Stop(RunOutcome::Stopped {
                    soft: false,
                    text_so_far: rs.full_text.clone(),
                });
            }
            return StepOutcome::Stop(self.stopped(StopLevel::Force, rs.full_text.clone(), em, st));
        }
        if let Some(error) = &stats.error {
            let verdict = self.model_failed(error, rs.round, false, em);
            if verdict.is_overflow()
                && !rs.overflow_compacted
                && self.compact(Reason::Overflow, true, None, &mut rs.guard, em).await
            {
                rs.overflow_compacted = true;
                return StepOutcome::Retry;
            }
            return StepOutcome::Stop(RunOutcome::ModelError {
                kind: verdict.kind,
                message: verdict.message,
            });
        }
        if stats.truncated {
            let verdict = self.model_failed(
                "The response stream ended without a finish reason — the answer was truncated. If two \
agents share one llama.cpp server, start it with interrupt_requests disabled.",
                rs.round,
                true,
                em,
            );
            return StepOutcome::Stop(RunOutcome::ModelError {
                kind: ModelErrorKind::Truncated,
                message: verdict.message,
            });
        }
        // A `length` finish short of the cap that was set means the window
        // ran out: the same verdict as an overflow, once per run.
        if !rs.overflow_compacted
            && stopped_early_by_length(&stats, rs.gen)
            && self.compact(Reason::Overflow, true, None, &mut rs.guard, em).await
        {
            rs.overflow_compacted = true;
            return StepOutcome::Retry;
        }

        st.set_final(&rs.full_text);
        self.hooks.emit(
            HookEvent::AfterModelResponse,
            kw! {"text" => rs.full_text, "round_index" => rs.round, "finish_reason" => stats.finish_reason},
        );
        em.emit(StreamEvent::ModelResponse {
            round: rs.round,
            chars: rs.full_text.chars().count() as u64,
            finish_reason: stats.finish_reason.clone(),
        });

        let calls = if self.tools.is_some() {
            rs.transport.extract_calls(&mut *self.engine, &rs.full_text)
        } else {
            Vec::new()
        };
        let mut turn = Message::assistant(&rs.full_text);
        turn.finish_reason = stats.finish_reason.clone();
        if rs.transport == Transport::Native {
            turn.tool_calls = calls.clone();
        }
        self.engine.append(turn);
        // The reply owns the text from here; the buffer is cleared before the
        // next attempt anyway.
        StepOutcome::Continue(ModelReply { text: std::mem::take(&mut rs.full_text), calls })
    }

    /// Phase three: hand the batch to the registry and put its results back
    /// in the history (I1, I3). Every result goes in the normal slot, and at
    /// most one reflection nudge per round follows, never for a final denial.
    async fn run_tools(
        &mut self,
        st: &mut RunState,
        rs: &mut RoundState<'_>,
        calls: Vec<ToolCall>,
        em: &mut Emitter<'_>,
    ) -> StepOutcome<Vec<ToolResult>> {
        let Some(tools) = self.tools.clone() else {
            // Unreachable: `calls` is only non-empty when tools are
            // registered, and the loop only runs a batch it was given.
            return StepOutcome::Continue(Vec::new());
        };
        if let Some(level) = self.halted() {
            // Work was left: calls the model asked for that will not run.
            return StepOutcome::Stop(self.stopped(level, st.final_text(), em, st));
        }
        // The whole batch is claimed before any of it runs: the budget may be
        // shared with sibling workers (D52.4).
        if let Err(e) = self.limits.reserve(LimitKind::ToolCalls, calls.len() as f64) {
            return StepOutcome::Stop(Self::budget_stop(e, em));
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
            em.emit(StreamEvent::Reflection {
                retry_count: rs.reflections,
                max_retries: self.reflection.max_retries,
                error_type: "tool_validation".into(),
                error_message: notes.join("; "),
            });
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
        em: &mut Emitter<'_>,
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
                em.emit(StreamEvent::Reflection {
                    retry_count: rs.output_retries,
                    max_retries: self.reflection.max_output_retries,
                    error_type: "output_validation".into(),
                    error_message: e.clone(),
                });
                let nudge = format!("{}\n\nError: {e}", self.reflection.output_error_prompt);
                rs.transport.append_nudge(&mut *self.engine, &nudge);
                rs.output_retries += 1;
                StepOutcome::Retry
            }
            Err(e) => {
                self.hooks.emit(HookEvent::OnOutputValidateError, kw! {"error" => e});
                em.emit(StreamEvent::Error {
                    error: format!("Output validation failed: {e}"),
                    context: "output_validation".into(),
                    recoverable: false,
                    kind: String::new(),
                });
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
        em: &mut Emitter<'_>,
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

/// Whether a `length` finish means the context ran out rather than the cap:
/// the answer stopped short of a `max_tokens` that was set, or none was.
pub fn stopped_early_by_length(stats: &crate::engine::RequestStats, gen: &GenParams) -> bool {
    if stats.finish_reason.as_deref() != Some("length") {
        return false;
    }
    let Some(cap) = gen.get("max_tokens").and_then(J::as_u64).filter(|c| *c > 0) else { return true };
    stats.tokens.is_some_and(|t| t < cap)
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
