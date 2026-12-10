// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The few Macrame moves every ledger is built from (Python `ledger.py`'s
//! `_put`, `_link`, `_edge`, `_concept`, `_related`, `_payload`, `_bulk`).
//!
//! Python writes these exact shapes, so a file either side wrote reads the
//! same on the other: a concept's content is its payload as Python's
//! `json.dumps(payload, ensure_ascii=False)` spells it, a new version
//! supersedes the open one (Doctrine III, never a rewrite), and an edge that
//! is already open is not asserted twice.

use std::time::{Duration, SystemTime};

use macrame::graph::{AttributeMode, EdgeAssertion, TraversalBuilder};
use macrame::temporal::ConceptVersion;
use macrame::util::timestamp;
use macrame::{ConceptUpsert, Database, DbError, ReadPlan};
use serde_json::{Map, Value as J};

use crate::error::Result;

/// A JSON object, in the order its keys were written.
pub type Payload = Map<String, J>;

/// The handle's own clock: strictly increasing, so two writes in one
/// microsecond still get two instants.
pub fn now(db: &Database) -> String {
    db.clock().now()
}

/// `ts` plus one microsecond, canonical.
pub fn after(ts: &str) -> Result<String> {
    let t = timestamp::parse(ts)?;
    Ok(timestamp::format(t + Duration::from_micros(1)))
}

/// The later of two canonical instants (they sort as text).
pub fn later(a: String, b: &str) -> String {
    if a.as_str() > b {
        a
    } else {
        b.to_string()
    }
}

/// Seconds since the epoch as Python's `time.time()` gives them.
pub fn epoch_now() -> f64 {
    SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

/// `payload` as Python's `json.dumps(payload, ensure_ascii=False)` writes it:
/// `", "` between items and `": "` after keys. Kept, not migrated away — see
/// [`PyFormatter`].
pub fn py_json(value: &J) -> String {
    let mut out = Vec::new();
    let mut ser = serde_json::Serializer::with_formatter(&mut out, PyFormatter);
    serde::Serialize::serialize(value, &mut ser).expect("a Value always serializes");
    String::from_utf8(out).expect("serde_json writes UTF-8")
}

/// Python's `json.dumps` spacing — **retained**, not scheduled for removal in
/// Silk `0.5.0`.
///
/// A ledger outlives the implementation that wrote it, so a payload this crate
/// rewrites has to be the same bytes Python wrote, or a version that nobody
/// touched reads as a changed value. Three places depend on it:
///
/// * a concept's `content` carries the payload's spelling verbatim, so a write
///   of an existing payload must not reformat it;
/// * the cost ledger is one append-only file that Python Silk and this crate
///   both wrote, and its lines are JSON as Python spelled them;
/// * [`crate::events`] records `<field>_chars` for a redacted field as Python
///   counted it, which is the same number only when the text is the same.
///
/// The cost is one `serde_json` formatter, so there is nothing to gain from
/// dropping it while a pre-Rust ledger can still be read or appended to. It
/// goes when the last one is out of reach, not on a version number.
struct PyFormatter;

/// The `", "` between items, written once for arrays and objects alike.
///
/// Python's `json.dumps` spells both separators the same way, so an array's
/// items and an object's keys are joined by this one function; only the first
/// item of either carries no separator at all.
fn comma<W: ?Sized + std::io::Write>(w: &mut W, first: bool) -> std::io::Result<()> {
    if first {
        Ok(())
    } else {
        w.write_all(b", ")
    }
}

impl serde_json::ser::Formatter for PyFormatter {
    fn begin_array_value<W: ?Sized + std::io::Write>(
        &mut self,
        w: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        comma(w, first)
    }

    fn begin_object_key<W: ?Sized + std::io::Write>(
        &mut self,
        w: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        comma(w, first)
    }

    fn begin_object_value<W: ?Sized + std::io::Write>(&mut self, w: &mut W) -> std::io::Result<()> {
        w.write_all(b": ")
    }
}

/// A concept's payload, or `{}` when its content is not a JSON object.
pub fn payload(node: &ConceptVersion) -> Payload {
    match serde_json::from_str::<J>(if node.content.is_empty() { "{}" } else { &node.content }) {
        Ok(J::Object(m)) => m,
        _ => Map::new(),
    }
}

/// The new version of a concept as an upsert that supersedes the open one.
pub fn version(id: &str, title: &str, payload: &J, start: &str) -> ConceptUpsert {
    ConceptUpsert::new(id, if title.is_empty() { id } else { title })
        .content(py_json(payload))
        .valid_from(start)
        .supersede(true)
}

/// Upsert one concept, closing its open version at the new one's start.
///
/// Python's `_put` does this as two writes because it predates
/// `supersede`; the result on disk is the same intervals. An open version
/// that starts at or after `now` (a clock that ran ahead) moves the new
/// start one microsecond past it, as Python does.
pub async fn put(db: &Database, id: &str, title: &str, payload: &J) -> Result<String> {
    let start = now(db);
    match db.upsert_concept(version(id, title, payload, &start)).await {
        Ok(()) => Ok(start),
        Err(DbError::ConceptSingleOpen { overlap }) => {
            let start = after(&overlap.existing_from)?;
            db.upsert_concept(version(id, title, payload, &start)).await?;
            Ok(start)
        }
        Err(e) => Err(e.into()),
    }
}

/// An edge asserted at `at`.
pub fn edge(source: &str, target: &str, kind: &str, at: &str) -> EdgeAssertion {
    let mut e = EdgeAssertion::new(source, target, kind);
    e.valid_from = at.to_string();
    e
}

fn plan_at(as_of: Option<&str>) -> ReadPlan {
    match as_of {
        Some(ts) => ReadPlan::new().valid_at(ts).recorded_at(ts),
        None => ReadPlan::new(),
    }
}

/// One concept as it stands, or as it stood at `as_of` (both axes, as
/// Python's `_when` reads).
pub async fn concept(db: &Database, id: &str, as_of: Option<&str>) -> Result<Option<ConceptVersion>> {
    Ok(db.concepts_by_id(&[id.to_string()], plan_at(as_of)).await?.into_iter().next())
}

/// Several concepts at once, in the order asked, absent ones left out.
pub async fn concepts(db: &Database, ids: &[String], as_of: Option<&str>) -> Result<Vec<ConceptVersion>> {
    if ids.is_empty() {
        return Ok(Vec::new());
    }
    Ok(db.concepts_by_id(ids, plan_at(as_of)).await?)
}

/// The ids one hop along `kind` from `start`; the start is not one.
pub async fn related_ids(db: &Database, start: &str, kind: &str, as_of: Option<&str>) -> Result<Vec<String>> {
    let mut walk = TraversalBuilder::new(start).max_depth(1).edge_types(vec![kind.to_string()]);
    if let Some(ts) = as_of {
        walk = walk.as_of_valid(ts).as_of_recorded(ts).attribute_mode(AttributeMode::AtTime);
    }
    let ids = walk.execute_ids(db.read_conn(), &now(db)).await?;
    Ok(ids.into_iter().filter(|id| id != start).collect())
}

/// The neighbours one hop along `kind`, with their text.
pub async fn related(
    db: &Database,
    start: &str,
    kind: &str,
    as_of: Option<&str>,
) -> Result<Vec<ConceptVersion>> {
    let ids = related_ids(db, start, kind, as_of).await?;
    concepts(db, &ids, as_of).await
}

/// Assert an edge unless it is already open (Python `_link`): an agent
/// retrying its own claim wants the fact, not a second claim of it.
pub async fn link(db: &Database, source: &str, target: &str, kind: &str) -> Result<()> {
    if related_ids(db, source, kind, None).await?.iter().any(|id| id == target) {
        return Ok(());
    }
    db.assert_edge(edge(source, target, kind, &now(db))).await?;
    Ok(())
}

/// Write `edges` in one atomic write, skipping the ones already open
/// (Python `_bulk`).
pub async fn bulk(db: &Database, edges: Vec<EdgeAssertion>) -> Result<()> {
    let mut fresh = Vec::with_capacity(edges.len());
    for e in edges {
        let open = related_ids(db, &e.source, &e.edge_type, None).await?;
        let dup = fresh.iter().any(|f: &EdgeAssertion| {
            f.source == e.source && f.target == e.target && f.edge_type == e.edge_type
        });
        if !open.contains(&e.target) && !dup {
            fresh.push(e);
        }
    }
    if !fresh.is_empty() {
        db.write_bulk_atomic(fresh).await?;
    }
    Ok(())
}

/// `ts` as Python's `_now_iso` writes it: `2026-11-29T12:00:00Z`.
pub fn iso_seconds(ts: &str) -> String {
    format!("{}Z", &ts[..19.min(ts.len())])
}

/// `2026-11-29T12:34:56Z` as `20261129<sep>123456` (file-name stamps).
pub fn timestamp_compact(iso: &str, sep: char) -> String {
    let digits: String = iso.chars().take(19).filter(char::is_ascii_digit).collect();
    let (date, time) = digits.split_at(8.min(digits.len()));
    format!("{date}{sep}{time}")
}

/// Now, as Python's `task_store._now_iso`.
pub fn now_iso() -> String {
    iso_seconds(&timestamp::format(SystemTime::now()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn py_json_spacing_matches_python() {
        let v = json!({"a": 1, "b": [1, 2], "c": {"d": null}, "é": "ü"});
        assert_eq!(py_json(&v), r#"{"a": 1, "b": [1, 2], "c": {"d": null}, "é": "ü"}"#);
        assert_eq!(py_json(&json!({})), "{}");
        assert_eq!(py_json(&json!([])), "[]");
    }

    #[test]
    fn iso_seconds_drops_the_fraction() {
        assert_eq!(iso_seconds("2026-11-29T12:34:56.123456Z"), "2026-11-29T12:34:56Z");
    }
}
