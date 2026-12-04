// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The [`LiveSink`]s and the [`DetachedLive`] this crate ships: the one
//! `silk-cli` prints with, and the two a test records with (§15.2, §15.3).
//!
//! `weave-silk` has the third of each, over `weave_core::Context` and
//! `weave_core::LiveHandle`; they live in Weave because those are the types
//! they adapt.

use std::io::Write;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use serde_json::Value;

use crate::kernel::{DetachedLive, DetachedOutcome, LiveSink};

/// One effect a sink saw, exactly as it arrived.
#[derive(Clone, Debug, PartialEq)]
pub enum Frame {
    /// A display control's new value.
    Display { name: String, value: Value },
    /// A chunk appended to an output port.
    Stream { port: String, value: Value },
    /// A progress report: 0–100, and what it is doing.
    Progress { percent: f64, message: Option<String> },
    /// A pulse on an output port.
    Pulse { port: String, value: Value },
}

/// The `LiveSink` `silk-cli` uses: one line per effect on a writer.
///
/// A terminal has no display controls, so a display becomes `display <name>:
/// <json>`; a stream's chunk is printed as it arrives (the CLI owns coalescing,
/// §15.3), and progress goes to the same writer rather than to stderr, so a
/// piped run keeps its effects in order.
pub struct PrintSink<W: Write> {
    out: W,
}

impl<W: Write> PrintSink<W> {
    /// Print to *out*.
    pub fn new(out: W) -> Self {
        Self { out }
    }
}

impl PrintSink<std::io::Stdout> {
    /// Print to standard output.
    pub fn stdout() -> Self {
        Self::new(std::io::stdout())
    }
}

impl<W: Write> PrintSink<W> {
    /// Write one line; a sink never fails a compute over a closed pipe.
    fn line(&mut self, prefix: &str, name: &str, value: Option<&Value>) {
        let written = match value {
            Some(value) => writeln!(self.out, "{prefix} {name}: {value}"),
            None => writeln!(self.out, "{prefix} {name}"),
        };
        let _ = written.and_then(|()| self.out.flush());
    }
}

impl<W: Write> LiveSink for PrintSink<W> {
    fn display(&mut self, name: &str, value: Value) {
        self.line("display", name, Some(&value));
    }

    fn stream(&mut self, port: &str, value: Value) {
        self.line("stream", port, Some(&value));
    }

    fn progress(&mut self, percent: f64, message: Option<&str>) {
        let text = match message {
            Some(message) => format!("progress {percent:.0}% {message}"),
            None => format!("progress {percent:.0}%"),
        };
        let _ = writeln!(self.out, "{text}").and_then(|()| self.out.flush());
    }

    fn pulse(&mut self, port: &str, value: Value) {
        self.line("pulse", port, Some(&value));
    }
}

/// The sink a test reads: every effect, in order, kept.
#[derive(Clone, Debug, Default)]
pub struct RecordingSink {
    frames: Vec<Frame>,
}

impl RecordingSink {
    /// A sink that has seen nothing yet.
    pub fn new() -> Self {
        Self::default()
    }

    /// Every effect, in the order the kernel produced them.
    pub fn frames(&self) -> &[Frame] {
        &self.frames
    }

    /// The values shown under *name*, in order.
    pub fn displays(&self, name: &str) -> Vec<&Value> {
        self.frames
            .iter()
            .filter_map(|frame| match frame {
                Frame::Display { name: shown, value } if shown == name => Some(value),
                _ => None,
            })
            .collect()
    }

    /// The last value shown under *name*, if any.
    pub fn last_display(&self, name: &str) -> Option<&Value> {
        self.displays(name).pop()
    }

    /// Take everything recorded so far.
    pub fn take(&mut self) -> Vec<Frame> {
        std::mem::take(&mut self.frames)
    }
}

impl LiveSink for RecordingSink {
    fn display(&mut self, name: &str, value: Value) {
        self.frames.push(Frame::Display { name: name.to_string(), value });
    }

    fn stream(&mut self, port: &str, value: Value) {
        self.frames.push(Frame::Stream { port: port.to_string(), value });
    }

    fn progress(&mut self, percent: f64, message: Option<&str>) {
        self.frames.push(Frame::Progress { percent, message: message.map(str::to_string) });
    }

    fn pulse(&mut self, port: &str, value: Value) {
        self.frames.push(Frame::Pulse { port: port.to_string(), value });
    }
}

/// The [`DetachedLive`] a test reads: every frame, in order, and the one
/// outcome the run finished with (§15.3).
///
/// Shared as `Arc<RecordingDetachedLive>`, because that is how the seam hands a
/// detached sink to a run: the run forwards from whatever task it is on while
/// the test keeps its own handle and [`wait_outcome`](Self::wait_outcome)s.
/// Everything is behind a lock rather than `&mut self` for the same reason.
#[derive(Debug, Default)]
pub struct RecordingDetachedLive {
    frames: Mutex<Vec<Frame>>,
    outcome: Mutex<Option<DetachedOutcome>>,
    /// Signalled whenever an outcome lands, so a test waits instead of polling.
    settled: Condvar,
}

impl RecordingDetachedLive {
    /// A sink that has seen nothing yet.
    pub fn new() -> Self {
        Self::default()
    }

    /// This sink as the seam wants it.
    pub fn shared() -> Arc<Self> {
        Arc::new(Self::new())
    }

    /// Every frame, in the order the run produced them.
    pub fn frames(&self) -> Vec<Frame> {
        self.lock_frames().clone()
    }

    /// The values streamed on *port*, in order.
    pub fn streams(&self, port: &str) -> Vec<Value> {
        self.lock_frames()
            .iter()
            .filter_map(|frame| match frame {
                Frame::Stream { port: shown, value } if shown == port => Some(value.clone()),
                _ => None,
            })
            .collect()
    }

    /// The values shown under *name*, in order.
    pub fn displays(&self, name: &str) -> Vec<Value> {
        self.lock_frames()
            .iter()
            .filter_map(|frame| match frame {
                Frame::Display { name: shown, value } if shown == name => Some(value.clone()),
                _ => None,
            })
            .collect()
    }

    /// The last value shown under *name*, if any.
    pub fn last_display(&self, name: &str) -> Option<Value> {
        self.displays(name).pop()
    }

    /// The pulses fired, in order.
    pub fn pulses(&self) -> Vec<(String, Value)> {
        self.lock_frames()
            .iter()
            .filter_map(|frame| match frame {
                Frame::Pulse { port, value } => Some((port.clone(), value.clone())),
                _ => None,
            })
            .collect()
    }

    /// How the run ended, once it has.
    pub fn outcome(&self) -> Option<DetachedOutcome> {
        self.lock_outcome().clone()
    }

    /// Wait, bounded, for the run to finish.
    ///
    /// `None` means the bound ran out: a run that never called
    /// [`DetachedLive::finish`] is exactly the stuck detached node the seam
    /// promises cannot happen, so a test asserts on this rather than sleeping.
    pub fn wait_outcome(&self, timeout: Duration) -> Option<DetachedOutcome> {
        let deadline = Instant::now() + timeout;
        let mut outcome = self.lock_outcome();
        while outcome.is_none() {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return None;
            }
            let (held, waited) = self.settled.wait_timeout(outcome, left).unwrap_or_else(|e| e.into_inner());
            outcome = held;
            if waited.timed_out() && outcome.is_none() {
                return None;
            }
        }
        outcome.clone()
    }

    fn lock_frames(&self) -> std::sync::MutexGuard<'_, Vec<Frame>> {
        self.frames.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn lock_outcome(&self) -> std::sync::MutexGuard<'_, Option<DetachedOutcome>> {
        self.outcome.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn push(&self, frame: Frame) {
        self.lock_frames().push(frame);
    }
}

impl DetachedLive for RecordingDetachedLive {
    fn display(&self, name: &str, value: Value) -> bool {
        self.push(Frame::Display { name: name.to_string(), value });
        true
    }

    fn stream(&self, port: &str, value: Value) -> bool {
        self.push(Frame::Stream { port: port.to_string(), value });
        true
    }

    fn progress(&self, percent: f64, message: Option<&str>) -> bool {
        self.push(Frame::Progress { percent, message: message.map(str::to_string) });
        true
    }

    fn pulse(&self, port: &str, value: Value) -> bool {
        self.push(Frame::Pulse { port: port.to_string(), value });
        true
    }

    /// Kept, and the waiters woken. A second finish keeps the first: a run
    /// ends once, and overwriting it would hide the double call a test is
    /// looking for.
    fn finish(&self, outcome: DetachedOutcome) -> bool {
        let mut slot = self.lock_outcome();
        if slot.is_some() {
            return false;
        }
        *slot = Some(outcome);
        drop(slot);
        self.settled.notify_all();
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_print_sink_prints_one_line_per_effect() {
        let mut sink = PrintSink::new(Vec::new());
        sink.display("status", serde_json::json!("ok"));
        sink.stream("response", serde_json::json!("chip"));
        sink.progress(42.0, Some("reading"));
        sink.pulse("done", serde_json::json!(true));
        let written = String::from_utf8(sink.out).unwrap();
        assert_eq!(
            written,
            "display status: \"ok\"\nstream response: \"chip\"\nprogress 42% reading\npulse done: true\n"
        );
    }

    #[test]
    fn the_recording_sink_keeps_the_order_and_reads_back_by_name() {
        let mut sink = RecordingSink::new();
        sink.display("status", serde_json::json!("first"));
        sink.display("status", serde_json::json!("second"));
        sink.progress(1.0, None);
        assert_eq!(sink.displays("status").len(), 2);
        assert_eq!(sink.last_display("status"), Some(&serde_json::json!("second")));
        assert_eq!(sink.take().len(), 3);
        assert!(sink.frames().is_empty(), "take() empties it");
    }

    #[test]
    fn the_detached_sink_keeps_its_frames_and_hands_back_one_outcome() {
        let live = RecordingDetachedLive::shared();
        assert_eq!(live.wait_outcome(Duration::from_millis(5)), None, "nothing has finished yet");
        live.display("status", serde_json::json!("Running."));
        live.stream("response", serde_json::json!("chunk"));
        live.progress(50.0, Some("half"));
        live.pulse("done", serde_json::json!(true));
        assert_eq!(live.streams("response"), vec![serde_json::json!("chunk")]);
        assert_eq!(live.last_display("status"), Some(serde_json::json!("Running.")));
        assert_eq!(live.pulses(), vec![("done".to_string(), serde_json::json!(true))]);
        assert_eq!(live.outcome(), None);

        let outputs = crate::kernel::Outputs::new().with("response", "hello");
        assert!(live.finish(DetachedOutcome::done(outputs.clone())));
        let outcome = live.wait_outcome(Duration::from_secs(5)).expect("the outcome landed");
        assert_eq!(outcome, DetachedOutcome::done(outputs));
        assert_eq!(outcome.kind(), "complete");
        // A second finish keeps the first: a run ends once.
        assert!(!live.finish(DetachedOutcome::failed(&crate::kernel::NodeError::new("late"))));
        assert_eq!(live.outcome().map(|outcome| outcome.kind()), Some("complete"));
        assert_eq!(live.frames().len(), 4);
    }
}
