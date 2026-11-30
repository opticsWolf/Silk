// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! What a failed model request was, before anything reacts to it
//! (SILK_RUST_PLAN §10.1, Python `model_errors.py`).
//!
//! The agent loop already classifies by message (`silk_core::model_errors`):
//! overflow triggers compaction, a retryable failure is asked again, a
//! terminal one ends the round. That is enough for the loop, and it is the
//! fallback here for any text a backend hands us.
//!
//! The clients in this crate know more, and say so before the loop has to
//! read prose: an HTTP status is a fact, and `Retry-After` is a number.
//! [`ErrorKind`] is that richer answer — `RateLimit` carries the wait the
//! server asked for, `Auth` and `BadRequest` are terminal without being
//! "unknown text". [`ErrorKind::as_model_kind`] maps back onto the loop's
//! three kinds so no decision changes.
//!
//! The default for text nobody recognises stays terminal: a new backend's
//! wording costs one request at most, never a retry loop.

use std::time::Duration;

use silk_core::model_errors::{classify_model_error, ModelErrorClass, ModelErrorKind};

/// What a failed request was, in the terms a caller acts on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    /// The prompt does not fit. Compaction's trigger, and nothing else's.
    Overflow,
    /// Worth asking again, after `retry_after` when the server named one.
    RateLimit { retry_after: Option<Duration> },
    /// Worth asking again as it is (transport blip, 5xx, dead sidecar).
    Transient,
    /// The credential was refused; repeating it cannot help.
    Auth,
    /// The request was malformed; a corrected request might work.
    BadRequest,
    /// Nothing about repeating the request helps.
    Terminal,
}

impl ErrorKind {
    /// The agent loop's three-kind view, so retry and fallback are
    /// unchanged by the extra detail.
    pub fn as_model_kind(&self) -> ModelErrorKind {
        match self {
            ErrorKind::Overflow => ModelErrorKind::Overflow,
            ErrorKind::RateLimit { .. } | ErrorKind::Transient => ModelErrorKind::Retryable,
            ErrorKind::Auth | ErrorKind::BadRequest | ErrorKind::Terminal => ModelErrorKind::Terminal,
        }
    }

    pub fn is_retryable(&self) -> bool {
        matches!(self, ErrorKind::RateLimit { .. } | ErrorKind::Transient)
    }

    pub fn is_terminal(&self) -> bool {
        matches!(self, ErrorKind::Auth | ErrorKind::BadRequest | ErrorKind::Terminal)
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            ErrorKind::Overflow => "overflow",
            ErrorKind::RateLimit { .. } => "rate_limit",
            ErrorKind::Transient => "transient",
            ErrorKind::Auth => "auth",
            ErrorKind::BadRequest => "bad_request",
            ErrorKind::Terminal => "terminal",
        }
    }
}

/// One failed request: the kind, the server's own words, and the parts a
/// person needs to fix it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelFailure {
    pub kind: ErrorKind,
    /// The endpoint or server the request went to.
    pub endpoint: String,
    /// The HTTP status, when there was one.
    pub status: Option<u16>,
    /// The server's message body, trimmed.
    pub detail: String,
    /// The retry-after the server asked for, copied from `kind` for a
    /// caller that only wants the number.
    pub retry_after: Option<Duration>,
}

impl ModelFailure {
    /// The message the loop classifies. The status code is in it on
    /// purpose: `classify_model_error` reads it, and so does a person.
    pub fn message(&self) -> String {
        match (self.status, &self.kind) {
            (Some(code), _) => {
                let mut text = format!("{} answered {code}", self.endpoint);
                if !self.detail.is_empty() {
                    text.push_str(&format!(": {}", self.detail));
                }
                text
            }
            // No status at all: the transport failed. It says "temporarily
            // unavailable" because that is the one thing known -- the
            // server did not answer, and a connection that refused or
            // died mid-answer is what asking again is for (D87).
            (None, ErrorKind::Transient) | (None, ErrorKind::RateLimit { .. }) => {
                let mut text = format!("{} is temporarily unavailable", self.endpoint);
                if !self.detail.is_empty() {
                    text.push_str(&format!(": {}", self.detail));
                }
                text
            }
            (None, _) => {
                let mut text = format!("{} failed", self.endpoint);
                if !self.detail.is_empty() {
                    text.push_str(&format!(": {}", self.detail));
                }
                text
            }
        }
    }

    /// The loop's class for this failure.
    pub fn class(&self) -> ModelErrorClass {
        ModelErrorClass { kind: self.kind.as_model_kind(), message: self.message() }
    }
}

impl std::fmt::Display for ModelFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message())
    }
}

/// Parse one `Retry-After` header: seconds, or an HTTP date.
pub fn parse_retry_after(value: &str) -> Option<Duration> {
    let text = value.trim();
    if text.is_empty() {
        return None;
    }
    if let Ok(secs) = text.parse::<u64>() {
        return Some(Duration::from_secs(secs));
    }
    // An HTTP date. Only the epoch-seconds form is worth reading: a
    // client that cannot parse it simply retries on its own schedule.
    chrono::DateTime::parse_from_rfc2822(text).ok().and_then(|when| {
        let delta = when.with_timezone(&chrono::Utc) - chrono::Utc::now();
        delta.to_std().ok()
    })
}

/// Classify an HTTP status and the body that came with it.
pub fn classify_status(status: u16, body: &str) -> ErrorKind {
    if is_overflow(body) {
        return ErrorKind::Overflow;
    }
    match status {
        401 | 403 => ErrorKind::Auth,
        429 => ErrorKind::RateLimit { retry_after: None },
        408 | 409 | 425 | 500 | 502 | 503 | 504 => ErrorKind::Transient,
        400 | 413 | 422 => {
            // A 400 whose body says the prompt is too long is an
            // overflow; the text check above caught that one.
            if is_overflow(body) {
                ErrorKind::Overflow
            } else {
                ErrorKind::BadRequest
            }
        }
        _ => ErrorKind::Terminal,
    }
}

/// Classify a transport failure, where there is no status at all.
pub fn classify_transport(message: &str) -> ErrorKind {
    if looks_like_transport(message) {
        return ErrorKind::Transient;
    }
    let class = classify_model_error(message, false);
    kind_from_model_class(message, &class)
}

/// Whether the text is a connection-level failure rather than the backend
/// refusing a request.
///
/// A refused connection, a reset, an unexpected end of body: none of these
/// are answers, so none of them can be terminal. The wording differs by
/// platform (Windows says "forcibly closed", Unix says "reset by peer"),
/// which is why this is a list and not one string.
fn looks_like_transport(message: &str) -> bool {
    let low = message.to_lowercase();
    [
        "connection refused",
        "connection reset",
        "connection closed",
        "connection aborted",
        "forcibly closed",
        "broken pipe",
        "unexpected eof",
        "error decoding response body",
        "error sending request",
        "incomplete message",
        "timed out",
        "timeout",
        "dns",
        "tcp connect error",
        "tls",
    ]
    .iter()
    .any(|needle| low.contains(needle))
}

/// A stream that died mid-body. Always transient: the response had begun,
/// so the server was there, and the failure is the transport's.
pub fn stream_failure(endpoint: &str, detail: &str) -> ModelFailure {
    let detail = detail.trim().replace('\n', " ");
    ModelFailure {
        kind: ErrorKind::Transient,
        endpoint: endpoint.to_string(),
        status: None,
        detail,
        retry_after: None,
    }
}

fn kind_from_model_class(message: &str, class: &ModelErrorClass) -> ErrorKind {
    match class.kind {
        ModelErrorKind::Overflow => ErrorKind::Overflow,
        ModelErrorKind::Truncated => ErrorKind::Terminal,
        ModelErrorKind::Retryable => {
            if message.to_lowercase().contains("rate limit") || message.contains("429") {
                ErrorKind::RateLimit { retry_after: None }
            } else {
                ErrorKind::Transient
            }
        }
        ModelErrorKind::Terminal => {
            let low = message.to_lowercase();
            if low.contains("401")
                || low.contains("403")
                || low.contains("unauthorized")
                || low.contains("api key")
            {
                ErrorKind::Auth
            } else if low.contains("400") || low.contains("invalid request") {
                ErrorKind::BadRequest
            } else {
                ErrorKind::Terminal
            }
        }
    }
}

/// Whether a message is a backend saying the prompt does not fit.
pub fn is_overflow(message: &str) -> bool {
    silk_core::model_errors::is_context_overflow(message)
}

/// A failed request from an HTTP response: status, body, and the headers
/// worth reading.
pub fn http_failure(endpoint: &str, status: u16, body: &str, retry_after: Option<&str>) -> ModelFailure {
    let detail = detail_of(body);
    let mut kind = classify_status(status, &detail);
    let wait = retry_after.and_then(parse_retry_after);
    if let (ErrorKind::RateLimit { .. }, Some(wait)) = (&kind, wait) {
        kind = ErrorKind::RateLimit { retry_after: Some(wait) };
    }
    ModelFailure { kind, endpoint: endpoint.to_string(), status: Some(status), detail, retry_after: wait }
}

/// A transport failure (DNS, refused connection, a timeout): the message
/// is the only evidence, so it is classified by text.
pub fn transport_failure(endpoint: &str, message: &str) -> ModelFailure {
    let detail = message.trim().replace('\n', " ");
    let kind = classify_transport(&detail);
    ModelFailure { kind, endpoint: endpoint.to_string(), status: None, detail, retry_after: None }
}

/// The server's own words, without the JSON wrapper when it used one.
pub fn detail_of(body: &str) -> String {
    let text = body.trim();
    if text.is_empty() {
        return String::new();
    }
    if let Ok(value) = serde_json::from_str::<serde_json::Value>(text) {
        let message = value.get("error").unwrap_or(&value);
        let text = match message {
            serde_json::Value::String(s) => s.clone(),
            serde_json::Value::Object(o) => o
                .get("message")
                .and_then(|m| m.as_str())
                .map(|s| s.to_string())
                .unwrap_or_else(|| message.to_string()),
            other => other.to_string(),
        };
        return text.trim().replace('\n', " ").chars().take(400).collect();
    }
    text.replace('\n', " ").chars().take(400).collect()
}

/// The backoff D87 asks for: 1 s, 2 s, 4 s …, capped, with jitter.
pub fn backoff_delay(attempt: u32, base: Duration, jitter: f64, seed: u64) -> Duration {
    let factor = 1u64 << attempt.min(10);
    let raw = base.saturating_mul(factor as u32).min(Duration::from_secs(60));
    if jitter <= 0.0 {
        return raw;
    }
    // A cheap deterministic jitter so a fan-out does not retry in lockstep.
    let noise = (seed.wrapping_mul(6364136223846793005).wrapping_add(attempt as u64) >> 33) as f64
        / (u32::MAX as f64 / 2.0);
    let scaled = raw.as_secs_f64() * (1.0 + jitter * noise.min(1.0));
    Duration::from_secs_f64(scaled.min(60.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_429_is_a_rate_limit_and_worth_asking_again() {
        let f = http_failure("http://127.0.0.1:8080", 429, "slow down", Some("3"));
        assert_eq!(f.kind, ErrorKind::RateLimit { retry_after: Some(Duration::from_secs(3)) });
        assert!(f.kind.is_retryable());
        assert_eq!(f.kind.as_model_kind(), ModelErrorKind::Retryable);
        assert_eq!(f.message(), "http://127.0.0.1:8080 answered 429: slow down");
    }

    #[test]
    fn a_five_hundred_is_transient() {
        for code in [500, 502, 503, 504] {
            assert_eq!(classify_status(code, ""), ErrorKind::Transient);
            assert!(classify_status(code, "").is_retryable());
        }
    }

    #[test]
    fn a_401_and_a_403_are_auth() {
        assert_eq!(classify_status(401, "unauthorized"), ErrorKind::Auth);
        assert_eq!(classify_status(403, "forbidden"), ErrorKind::Auth);
        assert!(classify_status(403, "").is_terminal());
    }

    #[test]
    fn a_four_hundred_saying_the_prompt_is_too_long_is_an_overflow() {
        assert_eq!(classify_status(400, "the prompt is too long for this model"), ErrorKind::Overflow);
        assert_eq!(classify_status(400, "unknown field 'toolz'"), ErrorKind::BadRequest);
    }

    #[test]
    fn a_killed_server_reads_as_transient() {
        let f = transport_failure("http://127.0.0.1:9", "error sending request: connection reset by peer");
        assert_eq!(f.kind, ErrorKind::Transient);
        assert!(f.message().contains("connection reset"));
        // The wording is what the loop's classifier reads, so it has to be
        // one it already knows.
        assert!(silk_core::model_errors::classify_model_error(&f.message(), false).is_retryable());
    }

    #[test]
    fn a_refused_connection_and_a_dead_body_are_both_transient() {
        for detail in [
            "tcp connect error: Connection refused (os error 10061)",
            "An existing connection was forcibly closed by the remote host",
            "error decoding response body",
        ] {
            let failure = transport_failure("http://127.0.0.1:9", detail);
            assert_eq!(failure.kind, ErrorKind::Transient, "{detail}");
            assert!(
                silk_core::model_errors::classify_model_error(&failure.message(), false).is_retryable(),
                "{detail} -> {}",
                failure.message()
            );
        }
        let stream = stream_failure("http://127.0.0.1:9", "unexpected end of body");
        assert_eq!(stream.kind, ErrorKind::Transient);
    }

    #[test]
    fn an_unrecognised_failure_is_terminal() {
        let f = transport_failure("http://x", "the model was retired");
        assert_eq!(f.kind, ErrorKind::Terminal);
        assert_eq!(f.kind.as_model_kind(), ModelErrorKind::Terminal);
        assert_eq!(f.status, None);
    }

    #[test]
    fn a_json_error_body_loses_its_wrapper() {
        assert_eq!(detail_of("{\"error\":{\"message\":\"bad key\"}}"), "bad key");
        assert_eq!(detail_of("{\"error\":\"nope\"}"), "nope");
        assert_eq!(detail_of("  plain text\nsecond line "), "plain text second line");
        assert_eq!(detail_of(""), "");
    }

    #[test]
    fn retry_after_reads_seconds_and_ignores_nonsense() {
        assert_eq!(parse_retry_after("2"), Some(Duration::from_secs(2)));
        assert_eq!(parse_retry_after("soon"), None);
        assert_eq!(parse_retry_after(""), None);
    }

    #[test]
    fn backoff_doubles_and_stays_under_a_minute() {
        let base = Duration::from_secs(1);
        assert_eq!(backoff_delay(0, base, 0.0, 7), Duration::from_secs(1));
        assert_eq!(backoff_delay(1, base, 0.0, 7), Duration::from_secs(2));
        assert_eq!(backoff_delay(2, base, 0.0, 7), Duration::from_secs(4));
        let jittered = backoff_delay(3, base, 0.25, 11);
        assert!(jittered >= Duration::from_secs(8) && jittered <= Duration::from_secs(10));
        assert!(backoff_delay(30, base, 0.0, 1) <= Duration::from_secs(60));
    }

    #[test]
    fn overflow_text_matches_python_patterns() {
        assert!(is_overflow("requested tokens (9000) exceed context size"));
        assert!(is_overflow("the KV cache is full"));
        assert!(!is_overflow("all good"));
    }
}
