// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The plugin control channel (OKFGRAPH plan §7.3; process.md "Child control
//! requests").
//!
//! Everything Silk asks of the host or of another plugin goes here as one
//! `control` frame wrapping a weave-control JSON-RPC request, and comes back as
//! `control_result`:
//!
//! * graph-authoring tools (`graph.*`, `node.*`), through a
//!   [`WeaveControlClient`] over [`Transport::in_memory`];
//! * `craie.*`, which the runtime routes through that same client
//!   (`CraieClient::over_weave`), and which the host forwards to Craie because
//!   the manifest lists `craie` in `calls`;
//! * `brocart.*`, through [`ChannelBrocart`], a [`BrocartRoute`] the runtime's
//!   Brocart client sends every call to.
//!
//! A call that does not come back within [`ControlChannel::TIMEOUT`] is
//! cancelled with `control_cancel` and fails; a channel whose host has gone
//! fails every waiting call at once.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{json, Value as J};
use silk_okf::{BrocartRoute, BrocartRouteFuture};
use silk_tools::weave::{ControlError, Transport, WeaveControlClient};

use crate::out::Out;

/// A control call's failure: the inner JSON-RPC error, or the channel's own.
#[derive(Clone, Debug, PartialEq)]
pub struct ChannelError {
    /// The JSON-RPC code, when the host or the target answered with one.
    pub code: Option<i64>,
    pub message: String,
    pub data: Option<J>,
}

impl std::fmt::Display for ChannelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.code {
            Some(code) => write!(f, "{} ({code})", self.message),
            None => f.write_str(&self.message),
        }
    }
}

impl ChannelError {
    fn channel(message: impl Into<String>) -> Self {
        ChannelError { code: None, message: message.into(), data: None }
    }
}

/// Requests to the host, and the answers coming back.
pub struct ControlChannel {
    out: Out,
    next: AtomicU64,
    pending: Mutex<HashMap<u64, mpsc::Sender<J>>>,
    events: Mutex<VecDeque<J>>,
    closed: AtomicBool,
    timeout: Duration,
}

impl ControlChannel {
    /// How long one control call may take.
    pub const TIMEOUT: Duration = Duration::from_secs(30);

    /// A channel writing to *out*.
    pub fn new(out: Out) -> Arc<Self> {
        Self::with_timeout(out, Self::TIMEOUT)
    }

    /// A channel whose calls give up after *timeout*.
    pub fn with_timeout(out: Out, timeout: Duration) -> Arc<Self> {
        Arc::new(ControlChannel {
            out,
            next: AtomicU64::new(1),
            pending: Mutex::new(HashMap::new()),
            events: Mutex::new(VecDeque::new()),
            closed: AtomicBool::new(false),
            timeout,
        })
    }

    /// Call *method* on the host's control API, blocking.
    pub fn call(&self, method: &str, params: J) -> Result<J, ChannelError> {
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = mpsc::channel();
        // Re-check `closed` under the `pending` lock so `close()` cannot race
        // between the check and the insert and strand the caller until timeout.
        {
            let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            if self.closed.load(Ordering::Acquire) {
                return Err(ChannelError::channel("the host's control channel is closed"));
            }
            pending.insert(id, tx);
        }
        let request = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
        if !self.out.send(&json!({"op": "control", "id": id, "request": request}), &[]) {
            self.forget(id);
            return Err(ChannelError::channel("the host stopped reading"));
        }
        let response = match rx.recv_timeout(self.timeout) {
            Ok(response) => response,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                self.forget(id);
                self.out.send(&json!({"op": "control_cancel", "id": id}), &[]);
                return Err(ChannelError::channel(format!(
                    "{method} did not answer within {}s",
                    self.timeout.as_secs_f64()
                )));
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                return Err(ChannelError::channel("the host's control channel closed"));
            }
        };
        if let Some(error) = response.get("error").filter(|e| !e.is_null()) {
            return Err(ChannelError {
                code: error.get("code").and_then(J::as_i64),
                message: error
                    .get("message")
                    .and_then(J::as_str)
                    .unwrap_or("control call failed")
                    .to_string(),
                data: error.get("data").cloned(),
            });
        }
        Ok(response.get("result").cloned().unwrap_or(J::Null))
    }

    fn forget(&self, id: u64) {
        self.pending.lock().unwrap_or_else(|e| e.into_inner()).remove(&id);
    }

    /// A `control_result` frame arrived.
    pub fn deliver(&self, id: u64, response: J) {
        let waiter = self.pending.lock().unwrap_or_else(|e| e.into_inner()).remove(&id);
        if let Some(waiter) = waiter {
            let _ = waiter.send(response);
        }
    }

    /// A `control_event` frame arrived.
    pub fn event(&self, event: J) {
        let mut events = self.events.lock().unwrap_or_else(|e| e.into_inner());
        if events.len() >= 256 {
            events.pop_front();
        }
        events.push_back(event);
    }

    /// The document events received so far, taken.
    pub fn take_events(&self) -> Vec<J> {
        self.events.lock().unwrap_or_else(|e| e.into_inner()).drain(..).collect()
    }

    /// The host is gone: fail every waiting call and refuse new ones.
    pub fn close(&self) {
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        self.closed.store(true, Ordering::Release);
        pending.clear();
    }

    /// How many calls are waiting.
    pub fn in_flight(&self) -> usize {
        self.pending.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    /// A weave-control client whose every call is a control frame.
    ///
    /// `weave.handshake` is answered here: the host's control API is
    /// `weave-control` by contract, and asking at startup would block the
    /// runtime's construction on a host that has not finished loading us.
    pub fn weave_client(self: &Arc<Self>) -> Result<WeaveControlClient, ControlError> {
        let channel = Arc::clone(self);
        let transport = Transport::in_memory(move |method, params| {
            if method == "weave.handshake" {
                return Ok(json!({
                    "contract": "weave-control",
                    "revision": params.get("revision").cloned().unwrap_or(J::Null),
                    "drafts": [],
                    "methods": [],
                }));
            }
            channel.call(method, params.clone()).map_err(|error| ControlError {
                code: error.code,
                message: error.message,
                data: error.data,
            })
        });
        WeaveControlClient::connect(transport, "silk")
    }
}

/// [`BrocartRoute`] over the control channel: `brocart.*` goes to the host,
/// which forwards it to the Brocart plugin (`calls = ["brocart"]`).
pub struct ChannelBrocart(pub Arc<ControlChannel>);

impl BrocartRoute for ChannelBrocart {
    fn call<'a>(&'a self, method: &'a str, params: J) -> BrocartRouteFuture<'a> {
        let channel = Arc::clone(&self.0);
        let method = method.to_string();
        Box::pin(async move {
            let calling = method.clone();
            let answer = tokio::task::spawn_blocking(move || channel.call(&calling, params))
                .await
                .map_err(|e| silk_okf::Error::BrocartUnavailable { detail: format!("{method}: {e}") })?;
            answer.map_err(|error| match error.code {
                Some(code) => silk_okf::Error::BrocartRpc {
                    method,
                    code,
                    message: error.message,
                    data: error.data.map(Box::new),
                },
                None => silk_okf::Error::BrocartUnavailable { detail: error.message },
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn call_after_close_fails_immediately_without_inserting_waiter() {
        let out = Out::new(Box::new(std::io::sink()));
        let channel = ControlChannel::with_timeout(out, Duration::from_secs(30));
        channel.close();
        let started = std::time::Instant::now();
        let err = channel.call("graph.describe", json!({})).unwrap_err();
        assert!(started.elapsed() < Duration::from_secs(1), "must not wait for timeout");
        assert!(err.message.contains("closed"), "{err}");
        assert_eq!(channel.in_flight(), 0);
    }
}
