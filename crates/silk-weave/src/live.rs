// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Silk's live effects as weave-node 2.0 frames (SILK_RUST_PLAN §15.2, §15.3,
//! §17.2; process.md "Detached computes").
//!
//! Two seams, one per way a Silk kind answers:
//!
//! * [`InlineFrames`] is `silk_nodes::LiveSink` for a compute that answers in
//!   line: each effect is an untagged `display` / `stream` / `progress` /
//!   `pulse` frame, written before the compute's `result`.
//! * [`CoalescingDetachedLive`] is `silk_nodes::DetachedLive` for a kind that
//!   hands its work to a run (`silk.agent`, `silk.orchestrator`): it forwards
//!   from whatever task the run is on to a [`LiveTarget`] — in the plugin a
//!   [`FrameTarget`], which tags each frame with the node's instance and ends
//!   the run with one `finished` frame.
//!
//! ## Throughput: ≤ 30 Hz per node (§17.2)
//!
//! A streaming agent produces 50–200 deltas a second. [`CoalescingDetachedLive`]
//! buffers **text** — `stream(port, "…")` per port and `display("chat", "…")` —
//! and flushes it at most once per [`COALESCE_WINDOW`] (33 ms ⇒ 30.3 Hz):
//!
//! * when a chunk arrives and the window has passed since the last flush;
//! * before anything that is not text (a structured event, progress, another
//!   display, a pulse), so the run's order on the wire never changes;
//! * immediately before `finish`, so the last tokens are never lost.
//!
//! One frame per text target per flush is what keeps a transcript exact: the
//! frames concatenate byte for byte to what the run produced.
//!
//! ## Pulses
//!
//! weave-node 2.0 carries pulses on the live channel and "applies queued
//! pulses with a successful completion", so a pulse is forwarded as it fires
//! (after the text before it) and the host holds it until `finished`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use serde_json::{json, Value as J};
use silk_nodes::{DetachedLive, DetachedOutcome, LiveSink};
use weave_node::wire::Outgoing;
use weave_node::Value;

use crate::kinds;
use crate::out::Out;

/// The window text is flushed at: 33 ms, so at most ~30 frames a second.
pub const COALESCE_WINDOW: Duration = Duration::from_millis(33);

/// The display name a transcript arrives under.
pub const CHAT: &str = "chat";

/// Where a detached run's effects go: the frame writer in the plugin, a
/// recorder in a test. Every method answers whether anyone still listens.
pub trait LiveTarget: Send + Sync + 'static {
    fn display(&self, name: &str, value: J) -> bool;
    fn stream(&self, port: &str, value: J) -> bool;
    fn progress(&self, percent: f64, message: Option<&str>) -> bool;
    fn pulse(&self, port: &str, value: J) -> bool;
    fn finish(&self, outcome: DetachedOutcome) -> bool;
}

/// A percentage as weave-node's `done` fraction, held to 0–1.
pub fn done_fraction(percent: f64) -> f64 {
    if percent.is_finite() {
        (percent / 100.0).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// A frame whose `"value"` is *value*, encoded for the wire.
pub fn encode_value(mut header: J, value: &J) -> Option<(J, Vec<u8>)> {
    let mut outgoing = Outgoing::new();
    match outgoing.value(&Value::from_json(value.clone())) {
        Ok(encoded) => {
            header["value"] = encoded;
            Some((header, outgoing.payload))
        }
        Err(_) => {
            outgoing.discard();
            None
        }
    }
}

// ── inline ───────────────────────────────────────────────────────────────

/// `silk_nodes::LiveSink` over the compute's untagged frames.
pub struct InlineFrames {
    out: Out,
    frames: u64,
}

impl InlineFrames {
    /// A sink writing to *out* for the length of one compute.
    pub fn new(out: Out) -> Self {
        InlineFrames { out, frames: 0 }
    }

    /// How many frames were written.
    pub fn frames(&self) -> u64 {
        self.frames
    }
}

impl LiveSink for InlineFrames {
    fn display(&mut self, name: &str, value: J) {
        self.frames += 1;
        self.out.send_value(json!({"op": "display", "name": name}), &value);
    }

    fn stream(&mut self, port: &str, value: J) {
        self.frames += 1;
        self.out.send_value(json!({"op": "stream", "port": port}), &value);
    }

    fn progress(&mut self, percent: f64, message: Option<&str>) {
        self.frames += 1;
        let mut frame = json!({"op": "progress", "done": done_fraction(percent)});
        if let Some(message) = message {
            frame["message"] = json!(message);
        }
        self.out.send(&frame, &[]);
    }

    fn pulse(&mut self, port: &str, _value: J) {
        self.frames += 1;
        self.out.send(&json!({"op": "pulse", "port": port}), &[]);
    }
}

/// A slow kind's sink while it computes beside the line: what it shows goes out
/// as the frames of a detached run.
pub struct TargetSink(pub Arc<dyn LiveTarget>);

impl LiveSink for TargetSink {
    fn display(&mut self, name: &str, value: J) {
        self.0.display(name, value);
    }

    fn stream(&mut self, port: &str, value: J) {
        self.0.stream(port, value);
    }

    fn progress(&mut self, percent: f64, message: Option<&str>) {
        self.0.progress(percent, message);
    }

    fn pulse(&mut self, port: &str, value: J) {
        self.0.pulse(port, value);
    }
}

/// A sink that keeps what a hook showed, for `hook_result.effects`.
#[derive(Debug, Default)]
pub struct RecordingLive {
    pub displays: Vec<(String, J)>,
    pub streams: Vec<(String, J)>,
    pub pulses: Vec<(String, J)>,
}

impl LiveSink for RecordingLive {
    fn display(&mut self, name: &str, value: J) {
        self.displays.push((name.to_string(), value));
    }
    fn stream(&mut self, port: &str, value: J) {
        self.streams.push((port.to_string(), value));
    }
    fn progress(&mut self, _percent: f64, _message: Option<&str>) {}
    fn pulse(&mut self, port: &str, value: J) {
        self.pulses.push((port.to_string(), value));
    }
}

/// A sink that drops everything (a cancel has nothing to show).
pub struct NullLive;

impl LiveSink for NullLive {
    fn display(&mut self, _name: &str, _value: J) {}
    fn stream(&mut self, _port: &str, _value: J) {}
    fn progress(&mut self, _percent: f64, _message: Option<&str>) {}
    fn pulse(&mut self, _port: &str, _value: J) {}
}

// ── detached frames ──────────────────────────────────────────────────────

/// What a finished run leaves for the node: the state it ended with.
pub type OnFinish = Box<dyn FnOnce(Option<J>) + Send>;

struct Gate {
    /// The `detached` frame has gone out: frames may follow it.
    open: bool,
    /// Frames the run sent before `detached` went out, in order.
    held: Vec<(J, Vec<u8>)>,
    /// The run has ended (or never detached): nothing more is sent.
    finished: bool,
    /// The host stopped reading.
    gone: bool,
}

/// [`LiveTarget`] over the protocol pipe for one detached instance.
///
/// A run may start forwarding before the compute that started it has returned
/// its token, so frames are **held** until [`open`](FrameTarget::open) — called
/// right after `{"op":"detached"}` is written — and the order on the wire is
/// always `detached`, live frames, `finished`.
pub struct FrameTarget {
    out: Out,
    instance: u64,
    gate: Mutex<Gate>,
    cancelled: AtomicBool,
    on_finish: Mutex<Option<OnFinish>>,
}

impl FrameTarget {
    /// A target for *instance*, closed until [`open`](Self::open).
    pub fn new(out: Out, instance: u64) -> Self {
        FrameTarget {
            out,
            instance,
            gate: Mutex::new(Gate { open: false, held: Vec::new(), finished: false, gone: false }),
            cancelled: AtomicBool::new(false),
            on_finish: Mutex::new(None),
        }
    }

    /// Call *f* with the run's final state when it finishes well.
    pub fn on_finish(self, f: OnFinish) -> Self {
        *self.on_finish.lock().unwrap_or_else(|e| e.into_inner()) = Some(f);
        self
    }

    /// The instance this target tags frames with.
    pub fn instance(&self) -> u64 {
        self.instance
    }

    /// The host asked to cancel: a failure is reported as `cancelled`.
    pub fn mark_cancelled(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    /// Whether the run has ended.
    pub fn is_finished(&self) -> bool {
        self.lock().finished
    }

    /// The `detached` frame is out: write what was held, and pass the rest on.
    pub fn open(&self) {
        let mut gate = self.lock();
        gate.open = true;
        for (header, payload) in std::mem::take(&mut gate.held) {
            if !self.out.send(&header, &payload) {
                gate.gone = true;
                break;
            }
        }
    }

    /// The compute did not detach: drop what was held and refuse the rest.
    pub fn discard(&self) {
        let mut gate = self.lock();
        gate.held.clear();
        gate.finished = true;
    }

    fn lock(&self) -> MutexGuard<'_, Gate> {
        self.gate.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn send_locked(&self, gate: &mut Gate, header: J, payload: Vec<u8>) -> bool {
        if gate.gone {
            return false;
        }
        if !gate.open {
            gate.held.push((header, payload));
            return true;
        }
        if !self.out.send(&header, &payload) {
            gate.gone = true;
            return false;
        }
        true
    }

    fn send(&self, header: J, payload: Vec<u8>) -> bool {
        let mut gate = self.lock();
        if gate.finished {
            return false;
        }
        self.send_locked(&mut gate, header, payload)
    }

    fn send_value(&self, header: J, value: &J) -> bool {
        match encode_value(header, value) {
            Some((header, payload)) => self.send(header, payload),
            None => true,
        }
    }
}

impl LiveTarget for FrameTarget {
    fn display(&self, name: &str, value: J) -> bool {
        self.send_value(json!({"op": "display", "instance": self.instance, "name": name}), &value)
    }

    fn stream(&self, port: &str, value: J) -> bool {
        self.send_value(json!({"op": "stream", "instance": self.instance, "port": port}), &value)
    }

    fn progress(&self, percent: f64, message: Option<&str>) -> bool {
        let mut frame = json!({"op": "progress", "instance": self.instance, "done": done_fraction(percent)});
        if let Some(message) = message {
            frame["message"] = json!(message);
        }
        self.send(frame, Vec::new())
    }

    fn pulse(&self, port: &str, _value: J) -> bool {
        self.send(json!({"op": "pulse", "instance": self.instance, "port": port}), Vec::new())
    }

    fn finish(&self, outcome: DetachedOutcome) -> bool {
        let mut gate = self.lock();
        if gate.finished {
            return false;
        }
        let mut final_state = None;
        let frame = match outcome {
            DetachedOutcome::Complete { outputs, pulses, displays, state } => {
                for (port, _) in pulses {
                    let header = json!({"op": "pulse", "instance": self.instance, "port": port});
                    self.send_locked(&mut gate, header, Vec::new());
                }
                for (name, value) in displays {
                    let header = json!({"op": "display", "instance": self.instance, "name": name});
                    if let Some((header, payload)) = encode_value(header, &value) {
                        self.send_locked(&mut gate, header, payload);
                    }
                }
                if let Some(ref text) = state.as_ref().filter(|s| !s.is_null()).map(J::to_string) {
                    let header = json!({"op": "set_state", "instance": self.instance, "state": text});
                    self.send_locked(&mut gate, header, Vec::new());
                }
                final_state = state;
                let mut outgoing = Outgoing::new();
                match outgoing.values(&kinds::output_values(&outputs)) {
                    Ok(values) => (
                        json!({"op": "finished", "instance": self.instance, "outputs": values}),
                        outgoing.payload,
                    ),
                    Err(message) => {
                        outgoing.discard();
                        let error = json!({"code": "failed", "message": message});
                        (json!({"op": "finished", "instance": self.instance, "error": error}), Vec::new())
                    }
                }
            }
            DetachedOutcome::Failed { message } => {
                let code = if self.cancelled.load(Ordering::Acquire) { "cancelled" } else { "failed" };
                let error = json!({"code": code, "message": message});
                (json!({"op": "finished", "instance": self.instance, "error": error}), Vec::new())
            }
        };
        let sent = self.send_locked(&mut gate, frame.0, frame.1);
        gate.finished = true;
        drop(gate);
        if let Some(f) = self.on_finish.lock().unwrap_or_else(|e| e.into_inner()).take() {
            f(final_state);
        }
        sent
    }
}

// ── coalescing ───────────────────────────────────────────────────────────

/// A clock the coalescer reads, so a test can move time instead of sleeping.
pub type Clock = Arc<dyn Fn() -> Instant + Send + Sync>;

/// One buffered run of text.
#[derive(Clone, Debug, PartialEq)]
enum Pending {
    Stream { port: String, text: String },
    Display { name: String, text: String },
}

impl Pending {
    fn target(&self) -> (bool, &str) {
        match self {
            Pending::Stream { port, .. } => (true, port),
            Pending::Display { name, .. } => (false, name),
        }
    }

    fn text(&self) -> &str {
        match self {
            Pending::Stream { text, .. } | Pending::Display { text, .. } => text,
        }
    }

    fn push_text(&mut self, more: &str) {
        match self {
            Pending::Stream { text, .. } | Pending::Display { text, .. } => text.push_str(more),
        }
    }
}

#[derive(Clone, Copy)]
enum Channel {
    Display,
    Stream,
}

impl Channel {
    fn is_text(self, name: &str, value: &J) -> bool {
        match self {
            Channel::Display => name == CHAT && value.is_string(),
            Channel::Stream => value.is_string(),
        }
    }

    fn pending(self, name: &str, text: String) -> Pending {
        match self {
            Channel::Display => Pending::Display { name: name.to_string(), text },
            Channel::Stream => Pending::Stream { port: name.to_string(), text },
        }
    }

    fn send(self, target: &dyn LiveTarget, name: &str, value: J) -> bool {
        match self {
            Channel::Display => target.display(name, value),
            Channel::Stream => target.stream(name, value),
        }
    }
}

struct Coalesce {
    target: Arc<dyn LiveTarget>,
    window: Duration,
    clock: Clock,
    last_flush: Instant,
    pending: Vec<Pending>,
    frames: u64,
    finished: bool,
    /// The last progress the run itself reported, to put back after waiting.
    activity: Option<(f64, Option<String>)>,
    /// Whether the host is showing the waiting progress for an open decision.
    waiting: bool,
}

impl Coalesce {
    fn push(&mut self, pending: Pending) {
        match (self.pending.last_mut(), &pending) {
            (Some(Pending::Stream { port, text }), Pending::Stream { port: next, text: more })
                if port == next =>
            {
                text.push_str(more);
            }
            (Some(Pending::Display { name, text }), Pending::Display { name: next, text: more })
                if name == next =>
            {
                text.push_str(more);
            }
            _ => self.pending.push(pending),
        }
    }

    fn due(&self) -> bool {
        (self.clock)().saturating_duration_since(self.last_flush) >= self.window
    }

    /// One frame per text target, in the order each target first spoke.
    fn flush(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        let mut frames: Vec<Pending> = Vec::new();
        for pending in std::mem::take(&mut self.pending) {
            match frames.iter_mut().find(|frame| frame.target() == pending.target()) {
                Some(frame) => frame.push_text(pending.text()),
                None => frames.push(pending),
            }
        }
        for frame in frames {
            let sent = match frame {
                Pending::Stream { port, text } => self.target.stream(&port, J::String(text)),
                Pending::Display { name, text } => self.target.display(&name, J::String(text)),
            };
            self.frames += 1;
            if !sent {
                break;
            }
        }
        self.last_flush = (self.clock)();
    }
}

/// `silk_nodes::DetachedLive` over a [`LiveTarget`], coalescing text to
/// ≤ 30 Hz per node (§17.2).
pub struct CoalescingDetachedLive {
    state: Mutex<Coalesce>,
}

impl CoalescingDetachedLive {
    /// A coalescer over *target*, flushing at [`COALESCE_WINDOW`].
    pub fn new(target: Arc<dyn LiveTarget>) -> Self {
        Self::with_window(target, COALESCE_WINDOW)
    }

    /// A coalescer that flushes text at most once per *window*.
    pub fn with_window(target: Arc<dyn LiveTarget>, window: Duration) -> Self {
        let clock: Clock = Arc::new(Instant::now);
        let now = clock();
        CoalescingDetachedLive {
            state: Mutex::new(Coalesce {
                target,
                window,
                clock,
                last_flush: now,
                pending: Vec::new(),
                frames: 0,
                finished: false,
                activity: None,
                waiting: false,
            }),
        }
    }

    /// Read the window's time from *clock* instead of `Instant::now`.
    pub fn with_clock(self, clock: Clock) -> Self {
        {
            let mut state = self.lock();
            state.last_flush = clock();
            state.clock = clock;
        }
        self
    }

    /// How many frames reached the target.
    pub fn frames(&self) -> u64 {
        self.lock().frames
    }

    /// The window text is flushed at.
    pub fn window(&self) -> Duration {
        self.lock().window
    }

    /// Show the waiting progress while a decision is open, or put the run's
    /// own last progress back once it closes. Calling it again with the same
    /// state does nothing.
    pub fn set_waiting(&self, waiting: bool) -> bool {
        let mut state = self.lock();
        if state.finished || state.waiting == waiting {
            return false;
        }
        state.waiting = waiting;
        state.flush();
        let (percent, message) = if waiting {
            (0.0, Some(silk_nodes::kinds::agent::WAITING_TEXT.to_string()))
        } else {
            state.activity.clone().unwrap_or((0.0, None))
        };
        let sent = state.target.progress(percent, message.as_deref());
        state.frames += 1;
        sent
    }

    /// Whether the run has handed its ending over.
    pub fn is_finished(&self) -> bool {
        self.lock().finished
    }

    fn lock(&self) -> MutexGuard<'_, Coalesce> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn send_coalesced(&self, channel: Channel, name: &str, value: J) -> bool {
        let mut state = self.lock();
        if state.finished {
            return false;
        }
        if channel.is_text(name, &value) {
            let text = value.as_str().unwrap_or_default().to_string();
            state.push(channel.pending(name, text));
            if state.due() {
                state.flush();
            }
            return true;
        }
        state.flush();
        let target = Arc::clone(&state.target);
        let sent = channel.send(&*target, name, value);
        state.frames += 1;
        sent
    }
}

impl DetachedLive for CoalescingDetachedLive {
    fn display(&self, name: &str, value: J) -> bool {
        self.send_coalesced(Channel::Display, name, value)
    }

    fn stream(&self, port: &str, value: J) -> bool {
        self.send_coalesced(Channel::Stream, port, value)
    }

    fn progress(&self, percent: f64, message: Option<&str>) -> bool {
        let mut state = self.lock();
        if state.finished {
            return false;
        }
        state.flush();
        let sent = state.target.progress(percent, message);
        state.frames += 1;
        if message == Some(silk_nodes::kinds::agent::WAITING_TEXT) {
            state.waiting = true;
        } else {
            state.waiting = false;
            state.activity = Some((percent, message.map(str::to_string)));
        }
        sent
    }

    fn pulse(&self, port: &str, value: J) -> bool {
        let mut state = self.lock();
        if state.finished {
            return false;
        }
        state.flush();
        let sent = state.target.pulse(port, value);
        state.frames += 1;
        sent
    }

    fn finish(&self, outcome: DetachedOutcome) -> bool {
        let mut state = self.lock();
        if state.finished {
            return false;
        }
        state.flush();
        state.finished = true;
        let sent = state.target.finish(outcome);
        state.frames += 1;
        sent
    }
}

/// A [`LiveTarget`] that records every call: the tests' target.
#[derive(Default)]
pub struct RecordingTarget {
    pub calls: Mutex<Vec<(String, String, J)>>,
}

impl RecordingTarget {
    /// The calls so far: `(effect, name or port, value)`.
    pub fn calls(&self) -> Vec<(String, String, J)> {
        self.calls.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    fn note(&self, effect: &str, name: &str, value: J) -> bool {
        self.calls.lock().unwrap_or_else(|e| e.into_inner()).push((effect.into(), name.into(), value));
        true
    }
}

impl LiveTarget for RecordingTarget {
    fn display(&self, name: &str, value: J) -> bool {
        self.note("display", name, value)
    }
    fn stream(&self, port: &str, value: J) -> bool {
        self.note("stream", port, value)
    }
    fn progress(&self, percent: f64, message: Option<&str>) -> bool {
        self.note("progress", message.unwrap_or_default(), json!(percent))
    }
    fn pulse(&self, port: &str, value: J) -> bool {
        self.note("pulse", port, value)
    }
    fn finish(&self, outcome: DetachedOutcome) -> bool {
        self.note("finish", outcome.kind(), J::Null)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use silk_nodes::Outputs;

    #[test]
    fn text_waits_for_the_window_and_a_structured_event_flushes_it() {
        let target = Arc::new(RecordingTarget::default());
        let live = CoalescingDetachedLive::with_window(target.clone(), Duration::from_secs(60));
        live.stream("response", json!("Hello"));
        live.stream("response", json!(", "));
        assert!(target.calls().is_empty(), "text is buffered, not sent");
        live.stream("events", json!({"type": "run_start"}));
        let calls = target.calls();
        assert_eq!(calls[0], ("stream".into(), "response".into(), json!("Hello, ")));
        assert_eq!(calls[1].1, "events");
        assert_eq!(live.frames(), 2);
    }

    #[test]
    fn a_pulse_flushes_first_and_a_second_finish_is_refused() {
        let target = Arc::new(RecordingTarget::default());
        let live = CoalescingDetachedLive::new(target.clone());
        live.display(CHAT, json!("the answer"));
        live.pulse("done", json!(true));
        assert!(live.finish(DetachedOutcome::done(Outputs::new().with("response", "the answer"))));
        let calls = target.calls();
        let effects: Vec<&str> = calls.iter().map(|c| c.0.as_str()).collect();
        assert_eq!(effects, ["display", "pulse", "finish"]);
        assert!(live.is_finished());
        assert!(!live.finish(DetachedOutcome::Failed { message: "late".into() }));
        assert!(!live.stream("response", json!("after the end")));
    }

    #[test]
    fn ten_thousand_deltas_coalesce_byte_exact_under_the_ceiling() {
        let target = Arc::new(RecordingTarget::default());
        // A clock that moves 1 ms per delta: 10 000 deltas span 10 s.
        let base = Instant::now();
        let tick = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let clock_tick = tick.clone();
        let clock: Clock = Arc::new(move || base + Duration::from_millis(clock_tick.load(Ordering::SeqCst)));
        let live = CoalescingDetachedLive::new(target.clone()).with_clock(clock);
        let mut expected = String::new();
        for i in 0..10_000u32 {
            tick.fetch_add(1, Ordering::SeqCst);
            let delta = format!("tok{i}·é ");
            expected.push_str(&delta);
            live.stream("response", json!(delta));
        }
        live.finish(DetachedOutcome::done(Outputs::new()));
        let calls = target.calls();
        let text: String = calls
            .iter()
            .filter(|c| c.0 == "stream" && c.1 == "response")
            .map(|c| c.2.as_str().unwrap().to_string())
            .collect();
        assert_eq!(text, expected, "byte-exact");
        let frames = calls.iter().filter(|c| c.0 == "stream").count();
        // 10 s at ≤ 30.3 Hz, plus the final flush.
        assert!(frames <= 10_000 / 33 + 2, "{frames} frames");
        assert!(frames > 100, "{frames} frames: text still flows");
    }

    #[test]
    fn a_frame_target_holds_frames_until_it_opens() {
        let buffer = Arc::new(Mutex::new(Vec::<u8>::new()));
        struct Shared(Arc<Mutex<Vec<u8>>>);
        impl std::io::Write for Shared {
            fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(data);
                Ok(data.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let out = Out::new(Box::new(Shared(buffer.clone())));
        let target = FrameTarget::new(out.clone(), 7);
        target.stream("response", json!("early"));
        assert!(buffer.lock().unwrap().is_empty(), "held before detached");
        out.send(&json!({"op": "detached", "instance": 7}), &[]);
        target.open();
        target.finish(DetachedOutcome::done(Outputs::new().with("response", "x")));
        let bytes = buffer.lock().unwrap().clone();
        let mut reader = std::io::Cursor::new(bytes);
        let mut ops = Vec::new();
        while let Some((header, _)) = weave_node::wire::read_frame(&mut reader).unwrap() {
            ops.push(header["op"].as_str().unwrap().to_string());
            assert_eq!(header["instance"], 7);
        }
        assert_eq!(ops, ["detached", "stream", "finished"]);
        assert!(!target.stream("response", json!("late")));
    }

    #[test]
    fn a_frame_target_emits_set_state_before_finished() {
        let buffer = Arc::new(Mutex::new(Vec::<u8>::new()));
        struct Shared(Arc<Mutex<Vec<u8>>>);
        impl std::io::Write for Shared {
            fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(data);
                Ok(data.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let out = Out::new(Box::new(Shared(buffer.clone())));
        let target = FrameTarget::new(out.clone(), 9);
        out.send(&json!({"op": "detached", "instance": 9}), &[]);
        target.open();
        target.stream("response", json!("chunk"));
        target.finish(DetachedOutcome::Complete {
            outputs: Outputs::new().with("response", "chunk"),
            pulses: Vec::new(),
            displays: Vec::new(),
            state: Some(json!({"conv_id": "c1"})),
        });
        let bytes = buffer.lock().unwrap().clone();
        let mut reader = std::io::Cursor::new(bytes);
        let mut frames = Vec::new();
        while let Some((header, _)) = weave_node::wire::read_frame(&mut reader).unwrap() {
            frames.push(header);
        }
        let ops: Vec<&str> = frames.iter().map(|f| f["op"].as_str().unwrap()).collect();
        assert_eq!(ops, ["detached", "stream", "set_state", "finished"]);
        assert_eq!(frames[2]["instance"], 9);
        assert_eq!(frames[2]["state"], json!({"conv_id": "c1"}).to_string());
    }
}
