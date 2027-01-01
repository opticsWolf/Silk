// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Wall-clock helpers for the plain-file stores that sit beside the session
//! database (cost, run events, spill) and for `as_of` reads.

use std::time::{SystemTime, UNIX_EPOCH};

use chrono::{DateTime, SecondsFormat, Utc};

/// Now as `2026-11-29T12:00:00Z` (seconds, UTC).
pub fn now_iso() -> String {
    Utc::now().format("%Y-%m-%dT%H:%M:%SZ").to_string()
}

/// Now as RFC 3339 with microseconds (`2026-11-29T12:00:00.123456Z`), the
/// spelling the session server's own timestamps use.
pub fn now_timestamp() -> String {
    Utc::now().to_rfc3339_opts(SecondsFormat::Micros, true)
}

/// *secs* since the epoch as RFC 3339 with milliseconds, or `None` for a time
/// the calendar has no name for.
pub fn iso_at(secs: f64) -> Option<String> {
    DateTime::<Utc>::from_timestamp_millis((secs * 1000.0) as i64)
        .map(|at| at.to_rfc3339_opts(SecondsFormat::Millis, true))
}

/// Seconds since the epoch as a float.
pub(crate) fn epoch_now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

/// `2026-11-29T12:34:56Z` as `20261129<sep>123456` (file-name stamps).
pub(crate) fn timestamp_compact(iso: &str, sep: char) -> String {
    let digits: String = iso.chars().take(19).filter(char::is_ascii_digit).collect();
    let (date, time) = digits.split_at(8.min(digits.len()));
    format!("{date}{sep}{time}")
}

/// Whether `stamp` is at or before `as_of` on the wall clock. Both are RFC
/// 3339 when the session server produced them; unparseable text falls back to
/// the lexical order the server's timestamps also follow.
pub(crate) fn at_or_before(stamp: &str, as_of: &str) -> bool {
    match (DateTime::parse_from_rfc3339(stamp), DateTime::parse_from_rfc3339(as_of)) {
        (Ok(a), Ok(b)) => a <= b,
        _ => stamp <= as_of,
    }
}
