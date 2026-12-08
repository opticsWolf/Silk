// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! What to do when a pool's server went away (G6) — the crash budget, as a
//! state machine with no process in it.
//!
//! A `llama-server` that holds a 30 GB model once is worth restarting; one
//! that dies every few seconds is a loop with a card as the bill. So a crash
//! is counted, the count expires after [`RESTART_WINDOW`], and past
//! [`MAX_RESTARTS`] the pool is `Failed` with a sentence saying how many times
//! it tried. *Crash* covers the two ways it happens — the server exited, or
//! the watcher gave up on `/health` — and an out-of-memory kill is simply the
//! first of them: to this machine the exit *is* the event, and the budget is
//! the backoff.
//!
//! Nothing here starts a process or reads a clock of its own: [`Recovery::observe`]
//! is given the instant, so the window can be tested in microseconds.

use std::time::{Duration, Instant};

/// What the actor should do about a pool whose server just went away.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Next {
    /// Start it again; the budget allows one more attempt.
    Restart,
    /// Stop trying. The message is what the pool's status row shows.
    GiveUp { message: String },
}

/// Crashes inside one window.
#[derive(Clone, Debug)]
pub struct Recovery {
    /// When each crash in the current window happened, oldest first.
    crashes: Vec<Instant>,
    /// How many restarts one window allows.
    budget: usize,
    /// How long a crash is remembered.
    window: Duration,
}

impl Recovery {
    pub fn new(budget: usize, window: Duration) -> Self {
        Recovery { crashes: Vec::new(), budget, window }
    }

    /// How many restarts the current window has spent: the `restarts` a
    /// status row reports.
    pub fn attempts(&self) -> usize {
        self.crashes.len()
    }

    /// A fresh start — a caller asking for the pool again — begins with a new
    /// budget (the pool that failed is not a dead end).
    pub fn clear(&mut self) {
        self.crashes.clear();
    }

    /// Record a crash at *now* and say what to do about it.
    ///
    /// Crashes older than the window are forgotten first, so a pool that dies
    /// once an hour keeps being restarted and one that dies every second is
    /// given up on.
    pub fn observe(&mut self, now: Instant) -> Next {
        let window = self.window;
        self.crashes.retain(|when| now.saturating_duration_since(*when) < window);
        if self.crashes.len() >= self.budget {
            return Next::GiveUp {
                message: format!(
                    "llama-server exited {} times in {} minutes; it was not restarted again",
                    self.budget,
                    window.as_secs() / 60
                ),
            };
        }
        self.crashes.push(now);
        Next::Restart
    }

    /// The error a failed retry reports: its own, then the attempt it retried,
    /// because a retry that fails too still says what the first one said —
    /// and only the one before it, so a pool retried many times does not grow
    /// its error with every attempt.
    pub fn merge(error: String, previous: Option<String>) -> String {
        match previous {
            Some(previous) => {
                let previous = previous.split(RETRY_SEPARATOR).next().unwrap_or_default();
                format!("{error}{RETRY_SEPARATOR}{previous}")
            }
            None => error,
        }
    }
}

/// The line between a retry's own error and the one it retried.
pub const RETRY_SEPARATOR: &str = "\n(the attempt before it)\n";

#[cfg(test)]
mod tests {
    use super::*;

    fn budget() -> Recovery {
        Recovery::new(3, Duration::from_secs(300))
    }

    #[test]
    fn a_crash_inside_the_window_is_restarted_until_the_budget_runs_out() {
        let mut recovery = budget();
        let start = Instant::now();
        for attempt in 0..3 {
            assert_eq!(recovery.observe(start), Next::Restart, "attempt {attempt}");
        }
        match recovery.observe(start) {
            Next::GiveUp { message } => {
                assert!(message.contains("exited 3 times in 5 minutes"), "{message}");
                assert!(message.contains("not restarted again"), "{message}");
            }
            Next::Restart => panic!("the fourth crash in the window must be given up on"),
        }
        assert_eq!(recovery.attempts(), 3, "a refused restart spends nothing");
    }

    #[test]
    fn a_crash_older_than_the_window_is_forgotten() {
        let mut recovery = budget();
        let start = Instant::now();
        for _ in 0..3 {
            let _ = recovery.observe(start);
        }
        // An hour later the budget is fresh: a pool that dies once an hour is
        // restarted, and only a pool that dies over and over is not.
        assert_eq!(recovery.observe(start + Duration::from_secs(3600)), Next::Restart);
        assert_eq!(recovery.attempts(), 1);
    }

    #[test]
    fn a_new_request_gives_the_pool_a_fresh_budget() {
        let mut recovery = budget();
        let start = Instant::now();
        for _ in 0..2 {
            let _ = recovery.observe(start);
        }
        recovery.clear();
        assert_eq!(recovery.attempts(), 0);
        assert_eq!(recovery.observe(start), Next::Restart);
    }

    #[test]
    fn a_retry_keeps_only_the_attempt_before_it() {
        let first = Recovery::merge("first: cannot bind".into(), None);
        assert_eq!(first, "first: cannot bind");
        let second = Recovery::merge("second: cannot bind".into(), Some(first));
        assert_eq!(second.split(RETRY_SEPARATOR).count(), 2);
        assert!(second.starts_with("second: cannot bind"));
        assert!(second.ends_with("first: cannot bind"), "{second}");
        // A third retry repeats only the second attempt's error, not the whole
        // history: the message stays bounded.
        let third = Recovery::merge("third: cannot bind".into(), Some(second));
        assert!(third.ends_with("second: cannot bind"), "{third}");
        assert!(!third.contains("first: cannot bind"), "{third}");
    }
}
