// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Shared helpers for the silk-core tests.

#![allow(dead_code)]

use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{json, Value as J};
use silk_core::calling::fence;
use silk_core::{AgentLoop, Hook, HookCtx, HookEvent, HookFlow, RetryPolicy, RunEvent, RunInput, RunOutcome};

/// A fenced call, as the model writes it.
pub fn call(name: &str, args: J) -> String {
    fence(name, args)
}

pub fn call0(name: &str) -> String {
    call(name, json!({}))
}

/// Run to the end; the outcome and every event.
pub async fn run(lp: &mut AgentLoop, input: &str) -> (RunOutcome, Vec<RunEvent>) {
    let mut events: Vec<RunEvent> = Vec::new();
    let outcome = lp.run(RunInput::text(input), &mut events).await;
    (outcome, events)
}

pub fn kinds(events: &[RunEvent]) -> Vec<&'static str> {
    events.iter().map(RunEvent::kind).collect()
}

pub fn count(events: &[RunEvent], kind: &str) -> usize {
    events.iter().filter(|e| e.kind() == kind).count()
}

/// No transient retries: a failure is final at once.
pub fn no_retry() -> RetryPolicy {
    RetryPolicy { retries: 0, base: Duration::from_millis(1), jitter: 0.0 }
}

/// Records every event it sees, with the tool name when there is one.
pub struct Recorder {
    pub id: String,
    pub events: Vec<HookEvent>,
    pub seen: Mutex<Vec<(HookEvent, Option<String>)>>,
    pub panic_on: Option<HookEvent>,
    pub flow: Mutex<Vec<(HookEvent, HookFlow)>>,
}

impl Recorder {
    pub fn all(id: &str) -> Arc<Recorder> {
        Self::on(id, HookEvent::ALL.to_vec())
    }

    pub fn on(id: &str, events: Vec<HookEvent>) -> Arc<Recorder> {
        Arc::new(Recorder {
            id: id.into(),
            events,
            seen: Mutex::default(),
            panic_on: None,
            flow: Mutex::default(),
        })
    }

    pub fn panicking(id: &str, on: HookEvent) -> Arc<Recorder> {
        Arc::new(Recorder {
            id: id.into(),
            events: HookEvent::ALL.to_vec(),
            seen: Mutex::default(),
            panic_on: Some(on),
            flow: Mutex::default(),
        })
    }

    pub fn times(&self, event: HookEvent) -> usize {
        self.seen.lock().unwrap().iter().filter(|(e, _)| *e == event).count()
    }

    pub fn tools_at(&self, event: HookEvent) -> Vec<String> {
        self.seen.lock().unwrap().iter().filter(|(e, _)| *e == event).filter_map(|(_, t)| t.clone()).collect()
    }
}

impl Hook for Recorder {
    fn id(&self) -> &str {
        &self.id
    }
    fn events(&self) -> &[HookEvent] {
        &self.events
    }
    fn on(&self, ctx: &mut HookCtx) -> HookFlow {
        self.seen.lock().unwrap().push((ctx.event, ctx.tool_name().map(str::to_string)));
        if self.panic_on == Some(ctx.event) {
            panic!("scripted hook panic");
        }
        self.flow
            .lock()
            .unwrap()
            .iter()
            .find(|(e, _)| *e == ctx.event)
            .map(|(_, f)| f.clone())
            .unwrap_or(HookFlow::Continue)
    }
}

/// A small xorshift PRNG: reproducible property tests, no dependency.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}
