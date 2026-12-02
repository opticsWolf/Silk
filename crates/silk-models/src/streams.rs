// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The one wait every response stream makes (G20).
//!
//! Three readers -- OpenAI-compatible SSE ([`crate::openai`]), provider SSE
//! and Ollama's NDJSON ([`crate::providers`]) -- each await the same three
//! things: the next item, a cancel, and silence. All three polled the watchdog
//! **before** the stream, and the idle clock only moved when a chunk was
//! pulled, so a consumer that was busy for longer than the limit while the
//! answer was already in the connection was told "no data for 300 s": a
//! retryable failure, which threw the answer away and asked for it again.
//!
//! Silence means "this reader waited and nothing came", so:
//!
//! * the stream is polled first, and a buffered item wins over a watchdog
//!   that has already expired;
//! * the clock is re-armed by the wait itself, so a reader that was not
//!   polling was not waiting;
//! * a stream that *is* polled and has nothing for the limit still ends on the
//!   watchdog, which is the failure the limit exists for.
//!
//! It lives here, once, because three copies of a rule is three chances to
//! get it wrong -- and one of the copies was.

use futures::{Stream, StreamExt};
use silk_core::engine::CancelToken;

use crate::errors::Idle;

/// What one wait on a response stream came to.
pub(crate) enum Polled<T> {
    /// The stream yielded an item; `None` is its end.
    Item(Option<T>),
    /// The cancel token was set while the stream was quiet.
    Cancelled,
    /// The stream was polled and had nothing to give for the idle limit.
    Idle,
}

/// Wait for the next item of `stream`, a cancel, or silence.
pub(crate) async fn next_or_idle<S, T>(stream: &mut S, cancel: &CancelToken, idle: &Idle) -> Polled<T>
where
    S: Stream<Item = T> + Unpin,
{
    // The reader starts waiting now: from here on, silence is this wait's,
    // not the time since the server last spoke.
    idle.touch();
    tokio::select! {
        biased;
        _ = cancel.cancelled() => Polled::Cancelled,
        item = stream.next() => Polled::Item(item),
        _ = idle.wait() => Polled::Idle,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    use futures::stream;

    #[tokio::test]
    async fn a_paused_reader_gets_what_was_buffered_instead_of_an_idle_failure() {
        // G20: the wait used to poll the watchdog before the stream, with a
        // clock that only moved when a chunk was pulled -- so a reader that
        // paused for longer than the limit failed on buffered data.
        let mut events = stream::iter([Ok::<_, ()>("one"), Ok("two")]);
        let idle = Idle::new(Duration::from_millis(100));
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(matches!(
            next_or_idle(&mut events, &CancelToken::new(), &idle).await,
            Polled::Item(Some(Ok("one")))
        ));
        assert!(matches!(
            next_or_idle(&mut events, &CancelToken::new(), &idle).await,
            Polled::Item(Some(Ok("two")))
        ));
        assert!(matches!(next_or_idle(&mut events, &CancelToken::new(), &idle).await, Polled::Item(None)));
    }

    #[tokio::test]
    async fn a_stream_that_is_polled_and_silent_still_ends_on_the_watchdog() {
        // The other half: the limit is what ends a server that stopped
        // talking, and it still measures the wait, not the pause.
        let mut events = stream::pending::<Result<&str, ()>>();
        let idle = Idle::new(Duration::from_millis(100));
        tokio::time::sleep(Duration::from_millis(200)).await;
        let started = Instant::now();
        assert!(matches!(next_or_idle(&mut events, &CancelToken::new(), &idle).await, Polled::Idle));
        assert!(started.elapsed() < Duration::from_secs(1), "took {:?}", started.elapsed());
    }

    #[tokio::test]
    async fn a_cancel_that_arrives_while_the_stream_is_quiet_is_reported_as_one() {
        let mut events = stream::pending::<Result<&str, ()>>();
        let idle = Idle::new(Duration::from_millis(50));
        let cancel = CancelToken::new();
        let token = cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(10)).await;
            token.cancel();
        });
        assert!(matches!(next_or_idle(&mut events, &cancel, &idle).await, Polled::Cancelled));
    }
}
