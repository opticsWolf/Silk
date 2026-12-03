// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The two [`LiveSink`]s this crate ships: the one `silk-cli` prints with, and
//! the one a test records with (§15.2).
//!
//! `weave-silk` has the third, over `weave_core::Context`; it lives in Weave
//! because that is the type it adapts.

use std::io::Write;

use serde_json::Value;

use crate::kernel::LiveSink;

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
}
