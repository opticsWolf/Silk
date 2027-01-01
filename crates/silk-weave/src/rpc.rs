// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! JSON-RPC errors for the `silk.*` namespace, and the bounded wait every
//! handler uses to reach Silk's async managers from a plain thread.

use std::future::Future;
use std::time::Duration;

use serde_json::{json, Value as J};
use weave_contracts::agent_ui::codes;

/// A `silk.*` call's failure: what `rpc_result.error` carries.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
#[error("{message} ({code})")]
pub struct RpcError {
    pub code: i64,
    pub message: String,
    pub data: Option<J>,
}

impl RpcError {
    /// JSON-RPC's "no such method".
    pub const METHOD_NOT_FOUND: i64 = -32601;
    /// JSON-RPC's "the parameters are wrong".
    pub const INVALID_PARAMS: i64 = -32602;
    /// JSON-RPC's "the server failed".
    pub const INTERNAL: i64 = -32603;
    /// Weave's own "this plugin is not granted that control call".
    pub const NOT_GRANTED: i64 = -32001;
    /// weave-agent-ui's "the request names nothing that exists".
    pub const NOT_FOUND: i64 = codes::NOT_FOUND;
    /// weave-agent-ui's "the blob is not known".
    pub const UNKNOWN_BLOB: i64 = codes::UNKNOWN_BLOB;
    /// weave-agent-ui's "the request is over a contract limit".
    pub const LIMIT: i64 = codes::LIMIT;
    /// weave-agent-ui's "understood, and refused".
    pub const REFUSED: i64 = codes::REFUSED;

    /// An error with *code* and *message*.
    pub fn new(code: i64, message: impl Into<String>) -> Self {
        RpcError { code, message: message.into(), data: None }
    }

    /// A parameter error.
    pub fn params(message: impl Into<String>) -> Self {
        Self::new(Self::INVALID_PARAMS, message)
    }

    /// An internal error.
    pub fn internal(message: impl Into<String>) -> Self {
        Self::new(Self::INTERNAL, message)
    }

    /// The error object `rpc_result` carries.
    pub fn to_json(&self) -> J {
        let mut out = json!({"code": self.code, "message": self.message});
        if let Some(data) = &self.data {
            out["data"] = data.clone();
        }
        out
    }
}

/// How long a handler waits for one of Silk's managers.
pub const WAIT_BOUND: Duration = Duration::from_secs(5);

/// Wait for *future* on *handle*, at most [`WAIT_BOUND`]: an actor that does
/// not answer becomes an error naming *what* was asked, never a hung RPC.
pub fn wait<T, F>(handle: &tokio::runtime::Handle, what: &str, future: F) -> Result<T, RpcError>
where
    F: Future<Output = T> + Send + 'static,
    T: Send + 'static,
{
    wait_for(handle, what, WAIT_BOUND, future)
}

/// [`wait`] with its own bound.
pub fn wait_for<T, F>(
    handle: &tokio::runtime::Handle,
    what: &str,
    bound: Duration,
    future: F,
) -> Result<T, RpcError>
where
    F: Future<Output = T> + Send + 'static,
    T: Send + 'static,
{
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    let task = handle.spawn(async move {
        let _ = tx.try_send(future.await);
    });
    let multi_thread = tokio::runtime::Handle::try_current()
        .is_ok_and(|current| current.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread);
    let received = if multi_thread {
        tokio::task::block_in_place(|| rx.recv_timeout(bound))
    } else {
        rx.recv_timeout(bound)
    };
    received.map_err(|error| {
        if matches!(error, std::sync::mpsc::RecvTimeoutError::Timeout) {
            task.abort();
            RpcError::internal(format!("{what} did not answer within {}s", bound.as_secs_f64()))
        } else {
            RpcError::internal(format!("{what} stopped before answering"))
        }
    })
}

/// A string argument, or `None`.
pub(crate) fn text_arg(params: &J, key: &str) -> Option<String> {
    params.get(key).and_then(J::as_str).map(str::to_string)
}

/// A required string argument.
pub(crate) fn str_arg(params: &J, key: &str) -> Result<String, RpcError> {
    match params.get(key) {
        Some(J::String(text)) => Ok(text.clone()),
        _ => Err(RpcError::params(format!("{key} is required"))),
    }
}

/// A required whole-number argument (a number or its text).
pub(crate) fn number_arg(params: &J, key: &str) -> Result<u64, RpcError> {
    match params.get(key) {
        Some(J::Number(number)) => {
            number.as_u64().ok_or_else(|| RpcError::params(format!("{key} must be a whole number")))
        }
        Some(J::String(text)) => {
            text.parse().map_err(|_| RpcError::params(format!("{key} must be a whole number")))
        }
        _ => Err(RpcError::params(format!("{key} is required"))),
    }
}

/// A flag argument, `false` when absent.
pub(crate) fn flag_arg(params: &J, key: &str) -> bool {
    params.get(key).and_then(J::as_bool).unwrap_or(false)
}

/// Typed parameters, or a parameter error naming the method.
pub(crate) fn parse<T: serde::de::DeserializeOwned>(method: &str, params: &J) -> Result<T, RpcError> {
    serde_json::from_value(params.clone()).map_err(|e| RpcError::params(format!("{method}: {e}")))
}

/// A typed result as JSON.
pub(crate) fn reply<T: serde::Serialize>(value: &T) -> Result<J, RpcError> {
    serde_json::to_value(value).map_err(|e| RpcError::internal(format!("the reply does not serialize: {e}")))
}
