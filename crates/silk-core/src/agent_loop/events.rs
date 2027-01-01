// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Where a run's events go: numbered per run, gap-free, into an [`EventSink`].

use std::time::{SystemTime, UNIX_EPOCH};

use silk_wire::{Envelope, StreamEvent, WireEvent};
use tokio::sync::mpsc;

use super::{RunIds, RunState};
use crate::compaction::{CompactionReport, Reason};
use crate::control::StopLevel;
use crate::engine::RequestStats;
use crate::hooks::{HookNote, HookOutcome};
use crate::limits::LimitExceeded;
use crate::model_errors::ModelErrorClass;
use crate::outcome::RunOutcome;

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

pub(super) fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

/// A run's event stream: numbers each event, and knows the shape of the
/// events the loop puts on it more than once.
pub(super) struct RunEmitter<'a> {
    sink: &'a mut dyn EventSink,
    seq: u64,
    pub(super) alive: bool,
}

impl<'a> RunEmitter<'a> {
    pub(super) fn new(sink: &'a mut dyn EventSink) -> Self {
        RunEmitter { sink, seq: 0, alive: true }
    }

    pub(super) fn emit(&mut self, event: StreamEvent) {
        if !self.alive {
            return;
        }
        let seq = self.seq;
        self.seq += 1;
        self.alive = self.sink.emit(RunEvent { seq, ts: now(), event });
    }

    /// What the hooks said about an event, as `hook.note`s.
    pub(super) fn hook_notes(&mut self, outcome: HookOutcome) {
        for HookNote { hook, text } in outcome.notes {
            self.emit(StreamEvent::HookNote { hook, text });
        }
    }

    /// An `error` event.
    pub(super) fn error(&mut self, error: String, context: &str, recoverable: bool, kind: &str) {
        self.emit(StreamEvent::Error { error, context: context.into(), recoverable, kind: kind.into() });
    }

    /// A model failure, as the stream reports it.
    pub(super) fn model_error(&mut self, verdict: &ModelErrorClass) {
        self.error(verdict.message.clone(), "stream_response", verdict.is_retryable(), verdict.kind.as_str());
    }

    /// A tripped usage cap: `usage.limit`, then the error, then the outcome.
    pub(super) fn budget_stop(&mut self, e: LimitExceeded) -> RunOutcome {
        self.emit(StreamEvent::UsageLimit {
            limit_type: e.kind.as_str().into(),
            scope: e.scope.as_str().into(),
            limit_value: e.limit,
            current_value: e.used,
        });
        self.error(e.message, "usage_limits", false, "");
        RunOutcome::UsageLimit { limit: e.kind }
    }

    /// The run's last text, as `final.result`.
    pub(super) fn final_result(&mut self, stats: &RequestStats, text: &str, st: &RunState) {
        self.emit(StreamEvent::FinalResult {
            text: text.to_string(),
            tokens: stats.tokens.unwrap_or(st.total_tokens),
            input_tokens: stats.input_tokens.unwrap_or(0),
            tps: stats.tps.unwrap_or(0.0),
            finish_reason: stats.finish_reason.clone().unwrap_or_else(|| "stop".into()),
            error: None,
        });
    }

    /// A person's stop: the text so far as the final result, and the outcome.
    pub(super) fn stopped(
        &mut self,
        level: StopLevel,
        text: String,
        stats: &RequestStats,
        st: &RunState,
    ) -> RunOutcome {
        self.final_result(stats, &text, st);
        RunOutcome::Stopped { soft: level == StopLevel::Soft, text_so_far: text }
    }

    /// A compaction that changed the history.
    pub(super) fn compaction(&mut self, reason: Reason, report: CompactionReport) {
        self.emit(StreamEvent::Compaction {
            turns_dropped: report.turns_dropped,
            tokens_before: report.tokens_before,
            tokens_after: report.tokens_after,
            prefill_tokens: report.prefill_tokens,
            summary_ref: report.summary_ref,
            reason: reason.as_str().into(),
        });
    }

    /// A reflection nudge about to be sent.
    pub(super) fn reflection(
        &mut self,
        retry_count: u32,
        max_retries: u32,
        error_type: &str,
        error_message: String,
    ) {
        self.emit(StreamEvent::Reflection {
            retry_count,
            max_retries,
            error_type: error_type.into(),
            error_message,
        });
    }
}
