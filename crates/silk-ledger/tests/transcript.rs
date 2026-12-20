// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The transcript tree: `build_context == history` (the M-S2 gate).
//!
//! The model is what `GraphEngine.history` would hold: an append pushes, a
//! compaction replaces everything before its first kept entry with the
//! summary, a rewind goes back to the history as it was when that entry
//! was the leaf, and a fork starts a conversation from it. The ledger never
//! sees the model; after any sequence of those, rebuilding each
//! conversation from the ledger must give the model's history exactly, and
//! so must every earlier instant read `as_of`.

use std::collections::HashMap;
use std::sync::OnceLock;
use std::time::Duration;

use proptest::prelude::*;
use serde_json::{json, Map, Value as J};
use silk_ledger::transcript::BLOB_THRESHOLD;
use silk_ledger::{EntryKind, LedgerKind, LedgerRegistry, Links, TranscriptLedger};
use silk_okf::DaemonOptions;

fn registry() -> LedgerRegistry {
    LedgerRegistry::with_options(DaemonOptions { idle_exit: Duration::from_secs(1), ..Default::default() })
}

fn msg(role: &str, content: impl Into<String>) -> Map<String, J> {
    let J::Object(m) = json!({"role": role, "content": content.into()}) else { unreachable!() };
    m
}

fn rt() -> &'static tokio::runtime::Runtime {
    static RT: OnceLock<tokio::runtime::Runtime> = OnceLock::new();
    RT.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap()
    })
}

#[derive(Clone, Debug)]
enum Op {
    Append { conv: usize, role: usize, long: bool, word: u16 },
    Compact { conv: usize, pick: usize },
    Rewind { conv: usize, pick: usize, summary: bool },
    Fork { conv: usize, pick: usize },
    Checkpoint { conv: usize },
}

fn op() -> impl Strategy<Value = Op> {
    prop_oneof![
        6 => (0..4usize, 0..3usize, prop::bool::weighted(0.15), any::<u16>())
            .prop_map(|(conv, role, long, word)| Op::Append { conv, role, long, word }),
        1 => (0..4usize, any::<usize>()).prop_map(|(conv, pick)| Op::Compact { conv, pick }),
        2 => (0..4usize, any::<usize>(), any::<bool>()).prop_map(|(conv, pick, summary)| Op::Rewind { conv, pick, summary }),
        1 => (0..4usize, any::<usize>()).prop_map(|(conv, pick)| Op::Fork { conv, pick }),
        1 => (0..4usize).prop_map(|conv| Op::Checkpoint { conv }),
    ]
}

/// The history as the engine holds it: each turn with the entry that
/// carries it (`None` for a compaction's summary, which cannot be kept
/// first).
type History = Vec<(Option<String>, Map<String, J>)>;
/// (conversation, as-of instant, the context then).
type Checkpoint = (String, String, Vec<Map<String, J>>);

fn maps(h: &History) -> Vec<Map<String, J>> {
    h.iter().map(|(_, m)| m.clone()).collect()
}

async fn check(ops: Vec<Op>) -> Result<(), TestCaseError> {
    let dir = tempfile::tempdir().unwrap();
    let reg = registry();
    let t = TranscriptLedger::open_at(&reg, LedgerKind::Transcript.path_in(dir.path())).await.unwrap();

    let mut convs: Vec<(String, History)> = vec![(t.create("main", "coder").await.unwrap(), Vec::new())];
    let mut snaps: HashMap<String, History> = HashMap::new();
    // Entry ids each conversation itself created; the server's rewind only
    // follows a conversation's own chain (itself and its ancestors), so a
    // rewind in a property case must pick from the conversation it rewinds.
    let mut own: Vec<Vec<String>> = vec![Vec::new()];
    let mut checkpoints: Vec<Checkpoint> = Vec::new();
    let pick_target = |entries: &Vec<String>, pick: usize| -> Option<String> {
        let n = pick % (entries.len() + 1);
        (n > 0).then(|| entries[n - 1].clone())
    };

    for (step, op) in ops.into_iter().enumerate() {
        match op {
            Op::Append { conv, role, long, word } => {
                let c = conv % convs.len();
                let role = ["user", "assistant", "tool"][role];
                let text = if long {
                    format!("w{word} {}", "x".repeat(BLOB_THRESHOLD + 10))
                } else {
                    format!("w{word} step{step}")
                };
                let m = msg(role, text);
                let id = t
                    .append(&convs[c].0, m.clone(), Links { run_id: Some("r1"), files: &["a.rs".into()] })
                    .await
                    .unwrap();
                convs[c].1.push((Some(id.clone()), m));
                snaps.insert(id.clone(), convs[c].1.clone());
                own[c].push(id);
            }
            Op::Compact { conv, pick } => {
                let c = conv % convs.len();
                let keepable: Vec<usize> = convs[c]
                    .1
                    .iter()
                    .enumerate()
                    .filter(|(_, (id, _))| id.is_some())
                    .map(|(i, _)| i)
                    .collect();
                if keepable.is_empty() {
                    continue;
                }
                let k = keepable[pick % keepable.len()];
                let first = convs[c].1[k].0.clone().unwrap();
                let summary = msg("user", format!("summary at step {step}"));
                let id =
                    t.compact(&convs[c].0, summary.clone(), &first, json!({"reason": "test"})).await.unwrap();
                let mut h: History = vec![(None, summary)];
                h.extend(convs[c].1[k..].iter().cloned());
                convs[c].1 = h;
                snaps.insert(id.clone(), convs[c].1.clone());
                own[c].push(id);
            }
            Op::Rewind { conv, pick, summary } => {
                let c = conv % convs.len();
                let to = pick_target(&own[c], pick);
                let mut h = to.as_ref().map(|id| snaps[id].clone()).unwrap_or_default();
                let bsum = summary.then(|| msg("user", format!("left a branch at step {step}")));
                let leaf = t.rewind(&convs[c].0, to.as_deref(), bsum.clone()).await.unwrap();
                if let Some(b) = bsum {
                    let id = leaf.clone().unwrap();
                    h.push((Some(id.clone()), b));
                    snaps.insert(id.clone(), h.clone());
                    own[c].push(id);
                }
                prop_assert_eq!(t.head(&convs[c].0, None).await.unwrap().unwrap().leaf, leaf);
                convs[c].1 = h;
            }
            Op::Fork { conv, pick } => {
                if convs.len() >= 4 {
                    continue;
                }
                let c = conv % convs.len();
                let at = pick_target(&own[c], pick);
                let h = at.as_ref().map(|id| snaps[id].clone()).unwrap_or_default();
                let new = t.fork_in_place(&convs[c].0, at.as_deref(), "fork").await.unwrap();
                convs.push((new, h));
                own.push(Vec::new());
            }
            Op::Checkpoint { conv } => {
                let c = conv % convs.len();
                let head = t.head(&convs[c].0, None).await.unwrap().unwrap();
                let ts = head.valid_from().to_string();
                checkpoints.push((convs[c].0.clone(), ts, maps(&convs[c].1)));
            }
        }
    }

    for (conv, history) in &convs {
        prop_assert_eq!(t.build_context(conv, None).await.unwrap(), maps(history), "conversation {}", conv);
    }
    for (conv, ts, expected) in &checkpoints {
        prop_assert_eq!(&t.build_context(conv, Some(ts)).await.unwrap(), expected, "{} as of {}", conv, ts);
    }
    drop(t);
    reg.close_all().await.unwrap();
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 32, ..ProptestConfig::default() })]

    #[test]
    fn build_context_is_the_history(ops in prop::collection::vec(op(), 1..40)) {
        rt().block_on(check(ops))?;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn large_content_and_tool_results_are_blobs_read_back_whole() {
    let dir = tempfile::tempdir().unwrap();
    let reg = registry();
    let t = TranscriptLedger::open_at(&reg, LedgerKind::Transcript.path_in(dir.path())).await.unwrap();
    let conv = t.create("c", "a").await.unwrap();
    let big = "y".repeat(BLOB_THRESHOLD + 1);
    let a = t.append(&conv, msg("assistant", big.clone()), Links::default()).await.unwrap();
    let b = t.append(&conv, msg("tool", "small tool output"), Links::default()).await.unwrap();
    let c = t.append(&conv, msg("user", "short"), Links::default()).await.unwrap();

    let stored = |e: silk_ledger::Entry| e.message.get("content_blob").is_some();
    assert!(stored(t.entry(&a, None).await.unwrap().unwrap()), "over the threshold");
    assert!(stored(t.entry(&b, None).await.unwrap().unwrap()), "every tool result");
    assert!(!stored(t.entry(&c, None).await.unwrap().unwrap()));
    let ctx = t.build_context(&conv, None).await.unwrap();
    assert_eq!(ctx[0]["content"], json!(big));
    assert_eq!(ctx[1]["content"], json!("small tool output"));
    assert!(ctx.iter().all(|m| !m.contains_key("content_blob")));

    // The same bytes twice are one blob.
    let d = t.append(&conv, msg("assistant", big.clone()), Links::default()).await.unwrap();
    let sha = |e: silk_ledger::Entry| e.message["content_blob"].clone();
    assert_eq!(
        sha(t.entry(&a, None).await.unwrap().unwrap()),
        sha(t.entry(&d, None).await.unwrap().unwrap())
    );
    drop(t);
    reg.close_all().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rewind_keeps_the_abandoned_branch_and_redact_keeps_the_fact() {
    let dir = tempfile::tempdir().unwrap();
    let reg = registry();
    let t = TranscriptLedger::open_at(&reg, LedgerKind::Transcript.path_in(dir.path())).await.unwrap();
    let conv = t.create("c", "a").await.unwrap();
    let m1 = t.append(&conv, msg("user", "one"), Links::default()).await.unwrap();
    let m2 = t.append(&conv, msg("assistant", "two"), Links::default()).await.unwrap();
    let leaf = t.rewind(&conv, Some(&m1), Some(msg("user", "tried two"))).await.unwrap().unwrap();
    let bsum = t.entry(&leaf, None).await.unwrap().unwrap();
    assert_eq!(bsum.kind, EntryKind::BranchSummary);
    assert_eq!(bsum.payload["from_leaf"], json!(m2));
    assert!(t.entry(&m2, None).await.unwrap().is_some(), "nothing is deleted");
    let m3 = t.append(&conv, msg("assistant", "three"), Links::default()).await.unwrap();
    assert_eq!(m3.rsplit(':').next(), Some("4"), "seq keeps counting across a rewind");
    let texts: Vec<J> =
        t.build_context(&conv, None).await.unwrap().iter().map(|m| m["content"].clone()).collect();
    assert_eq!(texts, [json!("one"), json!("tried two"), json!("three")]);

    t.redact(&m1).await.unwrap();
    let e = t.entry(&m1, None).await.unwrap().unwrap();
    assert_eq!(e.payload["redacted"], json!(true));
    assert_eq!(t.build_context(&conv, None).await.unwrap()[0]["content"], json!(""));

    assert!(t.rewind(&conv, Some("msg:nope:1"), None).await.is_err());
    assert!(t.compact(&conv, msg("user", "s"), &m2, json!({})).await.is_err(), "m2 is off the current path");
    drop(t);
    reg.close_all().await.unwrap();
}
