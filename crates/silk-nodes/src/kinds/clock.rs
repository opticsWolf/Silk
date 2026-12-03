// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The clock a display node stamps its lines with.
//!
//! Two of Silk's sinks put a time on what they show: the Chat Log Display
//! writes `**🤖 AI** (07:42 PM):` per turn, and the Hook Monitor writes
//! `[19:42:07]` in front of every event. Both formats are Python's
//! (`time.strftime("%I:%M %p")` and `"%H:%M:%S"`), so one home for "epoch
//! seconds → that clock" is enough and neither kind carries its own.
//!
//! ## UTC, not the desktop's time zone
//!
//! Python read the *local* clock. A Rust library has no time zone of its own —
//! the process's is not one it may assume, and a `TimeZone` database is a
//! dependency this crate does not have — so the stamp is UTC and the wire's
//! `ts` (which is what a tooltip or a log line elsewhere shows) is exact.
//! A display stamp that is off by the offset is a cosmetic difference; the
//! alternative was to guess at a zone and be right sometimes.
//!
//! Python's `%I` has no zero pad (`7:42 PM`, not `07:42 PM`) and its midnight
//! is `12`, both of which are kept: the point is that a line written by a V6
//! session and a line written here read the same.

/// Seconds since the Unix epoch, as `(hour, minute, second)` of the UTC day.
///
/// A negative or fractional timestamp is floored, as `time.localtime` does, and
/// a value that is not a number at all is midnight — a stamp is never a reason
/// for a display to fail.
fn utc_parts(ts: f64) -> (u32, u32, u32) {
    let seconds = if ts.is_finite() { ts.floor() } else { 0.0 };
    let of_day = seconds.rem_euclid(86_400.0) as u64;
    ((of_day / 3_600) as u32, ((of_day % 3_600) / 60) as u32, (of_day % 60) as u32)
}

/// `19:42:07` — Python's `%H:%M:%S`.
pub fn hh_mm_ss(ts: f64) -> String {
    let (hour, minute, second) = utc_parts(ts);
    format!("{hour:02}:{minute:02}:{second:02}")
}

/// `7:42 PM` — Python's `%I:%M %p`.
pub fn hh_mm_ampm(ts: f64) -> String {
    let (hour, minute, _) = utc_parts(ts);
    let suffix = if hour < 12 { "AM" } else { "PM" };
    let hour = match hour % 12 {
        0 => 12,
        other => other,
    };
    format!("{hour}:{minute:02} {suffix}")
}

/// The current time, for the one place Python used `time.time()` as a fallback.
pub fn now() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|since| since.as_secs_f64())
        .unwrap_or(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 2026-01-01T00:00:00Z, and a few fixed points either side of noon.
    #[test]
    fn the_clock_formats_the_way_python_does() {
        assert_eq!(hh_mm_ss(0.0), "00:00:00");
        assert_eq!(hh_mm_ampm(0.0), "12:00 AM");
        // 07:42:07 and 19:42:07 UTC.
        assert_eq!(hh_mm_ss(27_727.0), "07:42:07");
        assert_eq!(hh_mm_ampm(27_727.0), "7:42 AM");
        assert_eq!(hh_mm_ss(70_927.0), "19:42:07");
        assert_eq!(hh_mm_ampm(70_927.0), "7:42 PM");
        assert_eq!(hh_mm_ampm(43_200.0), "12:00 PM", "noon, not 0 PM");
    }

    #[test]
    fn a_timestamp_that_is_not_a_time_is_midnight_rather_than_a_failure() {
        assert_eq!(hh_mm_ss(f64::NAN), "00:00:00");
        assert_eq!(hh_mm_ss(f64::INFINITY), "00:00:00");
        assert_eq!(hh_mm_ss(-1.0), "23:59:59", "a whole second is floored, then wrapped");
    }

    #[test]
    fn now_is_a_plausible_epoch_stamp() {
        assert!(now() > 1_700_000_000.0, "the clock reads as seconds since 1970");
    }
}
