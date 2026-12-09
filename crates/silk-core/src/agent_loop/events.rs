// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Where a run's events go: numbered per run, gap-free, into an [`EventSink`].

use std::time::{SystemTime, UNIX_EPOCH};

use silk_wire::{Envelope, StreamEvent, WireEvent};
use tokio::sync::mpsc;

use super::RunIds;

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

pub(super) struct Emitter<'a> {
    pub(super) sink: &'a mut dyn EventSink,
    pub(super) seq: u64,
    pub(super) alive: bool,
}

impl Emitter<'_> {
    pub(super) fn emit(&mut self, event: StreamEvent) {
        if !self.alive {
            return;
        }
        let seq = self.seq;
        self.seq += 1;
        self.alive = self.sink.emit(RunEvent { seq, ts: now(), event });
    }
}
