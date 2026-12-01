// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! A crafted GGUF header must be refused, not walked.
//!
//! The probe reads counts out of the file and trusts them to describe a
//! file of that size. Two of those counts are attacker-controlled and were
//! unbounded: `kv_count` (how many KV pairs to walk) and an array's element
//! count. And the reader's skip turned a `u64` length into an `i64` seek,
//! so a length at or above 2^63 became a *backwards* seek — the reader
//! would re-read bytes it had already read and, with enough KVs, never
//! finish.
//!
//! These tests write such headers by hand. Every one of them must come
//! back with an error inside a couple of seconds; nothing here is a valid
//! model file, and the failure mode is what is under test.

use std::io::Write;
use std::time::{Duration, Instant};

use silk_models::gguf::{pack_header, pack_kv_int, pack_kv_str, read_gguf_meta, GgufError};

const T_STRING: u32 = 8;
const T_ARRAY: u32 = 9;

/// One KV whose value is an array of `count` `elem`s.
fn pack_kv_array(key: &str, elem: u32, count: u64) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(key.len() as u64).to_le_bytes());
    out.extend_from_slice(key.as_bytes());
    out.extend_from_slice(&T_ARRAY.to_le_bytes());
    out.extend_from_slice(&elem.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out
}

fn write_fixture(kvs: &[Vec<u8>], tensor_count: u64, kv_count: u64) -> tempfile::NamedTempFile {
    let mut f = tempfile::NamedTempFile::new().unwrap();
    f.write_all(&pack_header(tensor_count, kv_count, 3)).unwrap();
    for kv in kvs {
        f.write_all(kv).unwrap();
    }
    f.flush().unwrap();
    f
}

/// Refused, and refused now: a probe that spends minutes reading is the
/// bug, so the clock is part of the assertion. The message is returned so
/// a test can say which count was refused.
fn refused_quickly(f: &tempfile::NamedTempFile) -> String {
    let started = Instant::now();
    let result = read_gguf_meta(f.path());
    let elapsed = started.elapsed();
    assert!(elapsed < Duration::from_secs(2), "the reader took {elapsed:?}: it is looping");
    match result {
        Err(error) => error.to_string(),
        Ok(meta) => panic!("a crafted header was accepted: {meta:?}"),
    }
}

#[test]
fn a_string_length_above_i64_max_is_refused_not_seeked_backwards() {
    // One string element claiming a u64::MAX length. As an i64 that is -1,
    // so the old reader seeks one byte *backwards*, reads the same bytes
    // again and reports success.
    let mut kv = pack_kv_array("arr", T_STRING, 1);
    kv.extend_from_slice(&u64::MAX.to_le_bytes());
    let f = write_fixture(&[kv], 0, 1);
    assert_eq!(read_gguf_meta(f.path()), Err(GgufError::Truncated));
}

#[test]
fn an_array_count_no_gguf_could_hold_is_refused() {
    // 2^30 uint8 elements is a 1 GiB array in a 60-byte file: a seek past
    // the end, and not a value any model file carries.
    let kv = pack_kv_array("blob", 0, 1 << 30);
    let f = write_fixture(&[pack_kv_int("llama.context_length", 2048), kv], 0, 2);
    let message = refused_quickly(&f);
    assert!(message.contains("more than"), "the refusal must name the count: {message}");
}

#[test]
fn a_string_array_count_no_file_could_hold_is_refused() {
    // A tokenizer-vocabulary-shaped claim: 2^40 strings, each preceded by a
    // length. Walked one at a time that is hours of reads.
    let kv = pack_kv_array("tokenizer.ggml.tokens", T_STRING, 1 << 40);
    let mut bytes = kv;
    bytes.extend_from_slice(&[0u8; 64]);
    let f = write_fixture(&[bytes], 0, 1);
    let message = refused_quickly(&f);
    assert!(message.contains("more than"), "the refusal must name the count: {message}");
}

#[test]
fn a_kv_count_no_file_could_hold_is_refused_by_the_count() {
    // A header claiming 2^40 KV pairs. Walked one by one, that is a read
    // of the whole body a few bytes at a time; it has to be refused by the
    // count itself.
    let mut f = tempfile::NamedTempFile::new().unwrap();
    f.write_all(&pack_header(0, 1 << 40, 3)).unwrap();
    f.write_all(&[0u8; 64]).unwrap();
    f.flush().unwrap();
    let message = refused_quickly(&f);
    assert!(message.contains("more than"), "the refusal must name the count: {message}");
}

#[test]
fn a_skip_that_lands_past_the_file_is_a_truncation() {
    // A claim inside the file's own length would seek; this one is past
    // the end, and the reader must not continue as if it had read it.
    let kv = pack_kv_array("blob", 0, 4096);
    let f = write_fixture(&[pack_kv_int("llama.context_length", 2048), kv], 0, 2);
    assert_eq!(read_gguf_meta(f.path()), Err(GgufError::Truncated));
}

#[test]
fn a_cut_template_is_still_a_truncation() {
    // The template cut reads a capped prefix and skips the rest; a skip
    // into nowhere is a truncated file, not a silently short template.
    let mut kv = Vec::new();
    kv.extend_from_slice(&(23u64).to_le_bytes());
    kv.extend_from_slice(b"tokenizer.chat_template");
    kv.extend_from_slice(&T_STRING.to_le_bytes());
    kv.extend_from_slice(&(1u64 << 40).to_le_bytes());
    let f = write_fixture(&[kv], 0, 1);
    assert_eq!(read_gguf_meta(f.path()), Err(GgufError::Truncated));
}

#[test]
fn an_honest_file_is_still_read() {
    // The refusals above must not cost a real file its metadata.
    let f = write_fixture(
        &[pack_kv_int("llama.context_length", 8192), pack_kv_str("general.architecture", "llama")],
        1,
        2,
    );
    let meta = read_gguf_meta(f.path()).unwrap();
    assert_eq!(meta.context_length, Some(8192));
    assert_eq!(meta.architecture.as_deref(), Some("llama"));
}
