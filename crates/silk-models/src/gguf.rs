// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! A GGUF header probe that never touches the weights (SILK_RUST_PLAN
//! §10.3, Python `gguf_meta.py`).
//!
//! Only the file header and the metadata KV section are read, and the
//! scan stops as soon as the wanted keys are in hand. The tensor table is
//! never reached, so probing a multi-GB model costs a scan of the KV
//! section rather than a full parse with an mmap of the whole file.
//!
//! What the loader needs before the server starts:
//!
//! * `context_length` and `block_count`, which clamp the loader's spin
//!   boxes;
//! * `supports_tools`, read off the chat template, which decides a
//!   protocol: native `tools` in the request, or a text fence;
//! * for an embedding file, its width and pooling, which are the truth
//!   about the vectors the server will return;
//! * the head counts and key/value widths the KV-cache estimate needs.
//!
//! `supports_tools` is `None` when the file carries no chat template at
//! all (an embedding model, a vision projector), which is not the same
//! answer as `false`.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

/// The GGUF magic, first four bytes of every file.
pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";

/// The template cut: a longer value is read up to here and skipped past.
/// The signal is in the control flow near the top, and an unbounded read
/// from a file we are only probing is how a corrupt length field becomes
/// a memory spike.
pub const TEMPLATE_CAP: u64 = 256 * 1024;

/// The largest KV count a real file carries.
///
/// llama.cpp writes a few dozen metadata keys; a large multimodal file is
/// in the low hundreds. A million is far past anything a model file
/// honestly reaches, and below it every count still costs nothing but a
/// read, so this refuses a crafted header without touching a real one.
pub const MAX_KV_COUNT: u64 = 1 << 20;

/// The largest array a real file carries.
///
/// The big legitimate arrays are a tokenizer's vocabulary and its
/// per-token scores and types; llama.cpp caps the vocabulary well under
/// 2^18 today, and a million leaves four times that headroom. A count
/// above it can only be a DoS: it is walked (or skipped) one element at a
/// time, and a crafted count is how a probe becomes a long loop.
pub const MAX_ARRAY_COUNT: u64 = 1 << 20;

/// `(struct size, float?)` for the fixed-size scalar value types.
const SCALAR_SIZES: [(u32, u8, bool); 11] = [
    (0, 1, false),  // uint8
    (1, 1, false),  // int8
    (2, 2, false),  // uint16
    (3, 2, false),  // int16
    (4, 4, false),  // uint32
    (5, 4, false),  // int32
    (6, 4, true),   // float32
    (7, 1, false),  // bool
    (10, 8, false), // uint64
    (11, 8, false), // int64
    (12, 8, true),  // float64
];

const T_STRING: u32 = 8;
const T_ARRAY: u32 = 9;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GgufError {
    /// The first four bytes are not `GGUF`.
    NotGguf,
    /// A version this reader does not walk (big-endian files read as one).
    UnsupportedVersion(u32),
    /// The file ends inside a value.
    Truncated,
    /// A count in the header is larger than any real file of this kind
    /// holds. Refused before it can turn a probe into a long loop.
    TooLarge {
        what: &'static str,
        limit: u64,
    },
    /// A value type whose width this reader does not know. Whatever was
    /// read before it is kept by [`read_gguf_meta`].
    UnsupportedValueType(u32),
    Io(String),
}

impl std::fmt::Display for GgufError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GgufError::NotGguf => f.write_str("not a GGUF file"),
            GgufError::UnsupportedVersion(v) => write!(f, "unsupported GGUF version {v}"),
            GgufError::Truncated => f.write_str("truncated GGUF file"),
            GgufError::TooLarge { what, limit } => {
                write!(f, "the GGUF header claims more than {limit} {what}")
            }
            GgufError::UnsupportedValueType(t) => write!(f, "unsupported GGUF value type {t}"),
            GgufError::Io(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for GgufError {}

impl From<std::io::Error> for GgufError {
    fn from(e: std::io::Error) -> Self {
        GgufError::Io(e.to_string())
    }
}

fn scalar_size(vtype: u32) -> Option<(u8, bool)> {
    SCALAR_SIZES.iter().find(|(id, _, _)| *id == vtype).map(|(_, size, float)| (*size, *float))
}

/// llama.cpp's `<arch>.pooling_type` values that pool to one vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pooling {
    Unspecified,
    Mean,
    Cls,
    Last,
}

impl Pooling {
    pub fn from_id(id: u64) -> Option<Pooling> {
        match id {
            0 => Some(Pooling::Unspecified),
            1 => Some(Pooling::Mean),
            2 => Some(Pooling::Cls),
            3 => Some(Pooling::Last),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Pooling::Unspecified => "unspecified",
            Pooling::Mean => "mean",
            Pooling::Cls => "cls",
            Pooling::Last => "last",
        }
    }
}

/// Everything the loader can learn without loading the model.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GgufMeta {
    pub version: u32,
    /// `<arch>.context_length`.
    pub context_length: Option<u64>,
    /// `<arch>.block_count`.
    pub block_count: Option<u64>,
    /// `<arch>.embedding_length`.
    pub embedding_length: Option<u64>,
    /// `<arch>.attention.head_count`.
    pub head_count: Option<u64>,
    /// `<arch>.attention.head_count_kv`; a single value or the first of
    /// a per-layer array.
    pub head_count_kv: Option<u64>,
    /// `<arch>.attention.key_length`, when the file states it.
    pub key_length: Option<u64>,
    /// `<arch>.attention.value_length`, when the file states it.
    pub value_length: Option<u64>,
    /// `<arch>.pooling_type`.
    pub pooling: Option<Pooling>,
    /// `general.architecture`.
    pub architecture: Option<String>,
    /// `general.basename`, else `general.name`.
    pub name: Option<String>,
    /// The file's chat template, if it has one.
    pub chat_template: Option<String>,
    /// A rerank template, when the file carries one (`<arch>.rerank_template`).
    pub rerank_template: Option<String>,
    /// Whether the chat template was written for structured tool calling.
    /// `None` when the file carries no template.
    pub supports_tools: Option<bool>,
    /// Every `*_template` string the file carries, by key. The loaders
    /// show them; nothing else reads them.
    pub templates: BTreeMap<String, String>,
    /// Bytes the KV section occupied: a size hint for a progress line.
    pub kv_bytes: u64,
}

impl GgufMeta {
    /// The context window the file was trained for.
    pub fn context_length(&self) -> Option<u64> {
        self.context_length
    }

    /// The vector width an embedding file produces.
    pub fn embedding_width(&self) -> Option<u64> {
        self.embedding_length
    }
}

/// Whether a chat template was written for structured tool calling.
///
/// A heuristic, and deliberately the conservative one: it reads the
/// template rather than the model's name, and it wants both markers. A
/// false positive costs a run (a server handed a `tools` field it cannot
/// render refuses the request) while a false negative only falls back to
/// the fence protocol, which works everywhere.
pub fn template_supports_tools(template: &str) -> bool {
    let low = template.to_lowercase();
    low.contains("tools") && low.contains("tool_calls")
}

struct Cur<R> {
    r: R,
    /// Bytes consumed so far, for the KV-section size hint.
    pos: u64,
    /// The file's length. A seek past it succeeds on every platform and
    /// leaves the next read to notice, which is a walk that has already
    /// spent the distance the header asked for.
    len: u64,
}

impl<R: Read + Seek> Cur<R> {
    fn take(&mut self, n: u64) -> Result<Vec<u8>, GgufError> {
        if n > 64 * 1024 * 1024 {
            return Err(GgufError::Truncated);
        }
        let mut buf = vec![0u8; n as usize];
        self.r.read_exact(&mut buf).map_err(|_| GgufError::Truncated)?;
        self.pos = self.pos.saturating_add(n);
        Ok(buf)
    }

    fn u32(&mut self) -> Result<u32, GgufError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> Result<u64, GgufError> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }

    /// A count: `u32` in GGUF v1, `u64` from v2.
    fn len(&mut self, version: u32) -> Result<u64, GgufError> {
        if version == 1 {
            Ok(self.u32()? as u64)
        } else {
            self.u64()
        }
    }

    fn skip(&mut self, n: u64) -> Result<(), GgufError> {
        if n == 0 {
            return Ok(());
        }
        // A length at or above 2^63 is not a place in the file: as an i64
        // it is a *backwards* seek, which re-reads bytes already walked and
        // can keep the walk going for as long as the counts allow.
        if n > i64::MAX as u64 {
            return Err(GgufError::Truncated);
        }
        let end = self.pos.checked_add(n).ok_or(GgufError::Truncated)?;
        if end > self.len {
            return Err(GgufError::Truncated);
        }
        self.r.seek(SeekFrom::Current(n as i64)).map_err(|_| GgufError::Truncated)?;
        self.pos = end;
        Ok(())
    }

    fn text(&mut self, version: u32) -> Result<String, GgufError> {
        let n = self.len(version)?;
        if n > TEMPLATE_CAP {
            let head = self.take(TEMPLATE_CAP)?;
            self.skip(n - TEMPLATE_CAP)?;
            return Ok(String::from_utf8_lossy(&head).into_owned());
        }
        let raw = self.take(n)?;
        Ok(String::from_utf8_lossy(&raw).into_owned())
    }

    fn skip_text(&mut self, version: u32) -> Result<(), GgufError> {
        let n = self.len(version)?;
        self.skip(n)
    }
}

/// One KV value, as far as this reader cares: an integer scalar, a string,
/// or nothing (arrays, floats, bools are walked past).
enum Value {
    Int(u64),
    Text(String),
    Skipped,
}

fn read_value<R: Read + Seek>(c: &mut Cur<R>, vtype: u32, version: u32) -> Result<Value, GgufError> {
    if let Some((size, is_float)) = scalar_size(vtype) {
        let raw = c.take(size as u64)?;
        if is_float {
            return Ok(Value::Skipped);
        }
        let v = match size {
            1 => raw[0] as u64,
            2 => u16::from_le_bytes([raw[0], raw[1]]) as u64,
            4 => u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as u64,
            _ => u64::from_le_bytes([raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7]]),
        };
        return Ok(Value::Int(v));
    }
    match vtype {
        T_STRING => Ok(Value::Text(c.text(version)?)),
        T_ARRAY => {
            let elem = c.u32()?;
            let count = c.len(version)?;
            if count > MAX_ARRAY_COUNT {
                return Err(GgufError::TooLarge { what: "array elements", limit: MAX_ARRAY_COUNT });
            }
            if let Some((size, _)) = scalar_size(elem) {
                c.skip((size as u64).saturating_mul(count))?;
            } else if elem == T_STRING {
                for _ in 0..count {
                    c.skip_text(version)?;
                }
            } else {
                return Err(GgufError::UnsupportedValueType(elem));
            }
            Ok(Value::Skipped)
        }
        other => Err(GgufError::UnsupportedValueType(other)),
    }
}

/// Parse the header and KV pairs of a GGUF file.
///
/// A value type this reader cannot walk costs the keys after it, not the
/// ones already in hand (Python's `UnsupportedValue` rule): the spin-box
/// limits are worth more than a later exotic key.
pub fn read_gguf_meta(path: &Path) -> Result<GgufMeta, GgufError> {
    let file = File::open(path)?;
    let len = file.metadata()?.len();
    let mut c = Cur { r: BufReader::with_capacity(64 * 1024, file), pos: 0, len };
    let magic = c.take(4)?;
    if magic != GGUF_MAGIC {
        return Err(GgufError::NotGguf);
    }
    let version = c.u32()?;
    if !(1..=3).contains(&version) {
        return Err(GgufError::UnsupportedVersion(version));
    }
    let _tensor_count = c.len(version)?;
    let kv_count = c.len(version)?;
    if kv_count > MAX_KV_COUNT {
        return Err(GgufError::TooLarge { what: "key/value pairs", limit: MAX_KV_COUNT });
    }

    let mut meta = GgufMeta { version, ..Default::default() };
    for _ in 0..kv_count {
        let key = match c.text(version) {
            Ok(k) => k,
            Err(GgufError::Truncated) => return Err(GgufError::Truncated),
            Err(e) => return Err(e),
        };
        let vtype = c.u32()?;
        // Templates are strings and can be large: read them as text.
        if vtype == T_STRING && key.ends_with("_template") {
            let text = c.text(version)?;
            meta.note_template(&key, text);
            continue;
        }
        match read_value(&mut c, vtype, version) {
            Ok(Value::Int(v)) => meta.note_int(&key, v),
            Ok(Value::Text(t)) => meta.note_text(&key, t),
            Ok(Value::Skipped) => {}
            Err(GgufError::UnsupportedValueType(_)) => {
                if meta.context_length.is_none() && meta.block_count.is_none() {
                    return Err(GgufError::UnsupportedValueType(vtype));
                }
                break;
            }
            Err(e) => return Err(e),
        }
    }
    meta.kv_bytes = c.pos;
    Ok(meta)
}

impl GgufMeta {
    fn note_template(&mut self, key: &str, text: String) {
        match key {
            k if k.ends_with(".chat_template") || k == "tokenizer.chat_template" => {
                self.supports_tools = Some(template_supports_tools(&text));
                self.chat_template = Some(text.clone());
            }
            k if k.ends_with(".rerank_template") => {
                self.rerank_template = Some(text.clone());
            }
            _ => {}
        }
        self.templates.insert(key.to_string(), text);
    }

    fn note_text(&mut self, key: &str, text: String) {
        let text = text.trim().to_string();
        if text.is_empty() {
            return;
        }
        match key {
            "general.architecture" => self.architecture = Some(text),
            "general.basename" => self.name = Some(text),
            "general.name" => {
                self.name.get_or_insert(text);
            }
            _ => {}
        }
    }

    fn note_int(&mut self, key: &str, value: u64) {
        // Two-part keys only: a projector's `clip.vision.*` is not the
        // model's embedding width.
        match key {
            k if k.ends_with(".context_length") => self.context_length = Some(value),
            k if k.ends_with(".block_count") => self.block_count = Some(value),
            k if k.ends_with(".embedding_length") && key.matches('.').count() == 1 => {
                self.embedding_length = Some(value)
            }
            k if k.ends_with(".attention.head_count") => self.head_count = Some(value),
            k if k.ends_with(".attention.head_count_kv") => {
                if self.head_count_kv.is_none() {
                    self.head_count_kv = Some(value)
                }
            }
            k if k.ends_with(".attention.key_length") => self.key_length = Some(value),
            k if k.ends_with(".attention.value_length") => self.value_length = Some(value),
            k if k.ends_with(".pooling_type") && key.matches('.').count() == 1 => {
                self.pooling = self.pooling.or_else(|| Pooling::from_id(value));
            }
            _ => {}
        }
    }
}

/// The embedding identity of a GGUF file: the name vectors are filed
/// under, their width, and the pooling the server applies.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EmbeddingMeta {
    /// `general.basename`, else `general.name`.
    pub name: Option<String>,
    /// `<arch>.embedding_length`.
    pub width: Option<u64>,
    /// `<arch>.pooling_type`, as llama.cpp names it.
    pub pooling: Option<Pooling>,
}

/// Read only what identifies an embedding file's vectors.
pub fn read_embedding_meta(path: &Path) -> Result<EmbeddingMeta, GgufError> {
    let meta = read_gguf_meta(path)?;
    Ok(EmbeddingMeta { name: meta.name.clone(), width: meta.embedding_length, pooling: meta.pooling })
}

/// A VRAM estimate for a loaded model (§10.3 sizing).
///
/// Weights plus the KV cache, per slot:
/// `n_ctx × n_layers × kv_heads × head_dim × 2 × bytes(cache_type)`. The
/// answer is a number to compare against a card, never a promise: the
/// weights part needs the tensor sizes, so `weights_bytes` is passed in
/// by whoever measured the file.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VramEstimate {
    pub weights_bytes: u64,
    pub kv_bytes_per_slot: u64,
    pub slots: u32,
}

impl VramEstimate {
    pub fn total_bytes(&self) -> u64 {
        self.weights_bytes + self.kv_bytes_per_slot * self.slots as u64
    }

    pub fn total_mib(&self) -> u64 {
        self.total_bytes() / (1024 * 1024)
    }
}

/// Bytes one KV element of the cache takes, by llama.cpp's `--cache-type`.
pub fn cache_bytes_per_element(cache_type: &str) -> u64 {
    match cache_type.trim().to_ascii_lowercase().as_str() {
        "f32" | "" => 4,
        "f16" => 2,
        "q8_0" => 34 / 32,
        "q4_0" | "q4_1" => 1,
        _ => 2,
    }
}

/// The KV-cache estimate, in bytes, for one slot.
pub fn kv_bytes_per_slot(meta: &GgufMeta, n_ctx: u64, cache_type: &str) -> u64 {
    let layers = meta.block_count.unwrap_or(0);
    let heads = meta.head_count_kv.or(meta.head_count).unwrap_or(0);
    let dim = meta
        .key_length
        .or_else(|| meta.head_count.filter(|h| *h > 0).and_then(|h| meta.embedding_length.map(|e| e / h)))
        .unwrap_or(0);
    n_ctx * layers * heads * dim * 2 * cache_bytes_per_element(cache_type)
}

// -- writers, for fixtures --------------------------------------------------

/// Encode one string KV pair (v2/v3 layout). Test and tooling helper.
pub fn pack_kv_str(key: &str, value: &str) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(key.len() as u64).to_le_bytes());
    out.extend_from_slice(key.as_bytes());
    out.extend_from_slice(&T_STRING.to_le_bytes());
    out.extend_from_slice(&(value.len() as u64).to_le_bytes());
    out.extend_from_slice(value.as_bytes());
    out
}

/// Encode one uint32 KV pair (v2/v3 layout). Test and tooling helper.
pub fn pack_kv_int(key: &str, value: u32) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(key.len() as u64).to_le_bytes());
    out.extend_from_slice(key.as_bytes());
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&value.to_le_bytes());
    out
}

/// Encode a GGUF v2/v3 file header. Test and tooling helper.
pub fn pack_header(tensor_count: u64, kv_count: u64, version: u32) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(GGUF_MAGIC);
    out.extend_from_slice(&version.to_le_bytes());
    out.extend_from_slice(&tensor_count.to_le_bytes());
    out.extend_from_slice(&kv_count.to_le_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_fixture(kvs: &[Vec<u8>], tensor_count: u64, version: u32) -> tempfile::NamedTempFile {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        f.write_all(&pack_header(tensor_count, kvs.len() as u64, version)).unwrap();
        for kv in kvs {
            f.write_all(kv).unwrap();
        }
        f.flush().unwrap();
        f
    }

    #[test]
    fn reads_the_keys_the_loader_needs() {
        let f = write_fixture(
            &[
                pack_kv_int("qwen3.context_length", 32768),
                pack_kv_int("qwen3.block_count", 36),
                pack_kv_int("qwen3.embedding_length", 4096),
                pack_kv_int("qwen3.attention.head_count", 32),
                pack_kv_int("qwen3.attention.head_count_kv", 8),
                pack_kv_str("general.architecture", "qwen3"),
                pack_kv_str("general.basename", "qwen3-8b"),
            ],
            128,
            3,
        );
        let meta = read_gguf_meta(f.path()).unwrap();
        assert_eq!(meta.version, 3);
        assert_eq!(meta.context_length, Some(32768));
        assert_eq!(meta.block_count, Some(36));
        assert_eq!(meta.embedding_length, Some(4096));
        assert_eq!(meta.head_count, Some(32));
        assert_eq!(meta.head_count_kv, Some(8));
        assert_eq!(meta.architecture.as_deref(), Some("qwen3"));
        assert_eq!(meta.name.as_deref(), Some("qwen3-8b"));
        assert_eq!(meta.supports_tools, None, "no template, so no answer");
    }

    #[test]
    fn a_tool_template_means_native_tools() {
        let tmpl = "{% if tools %}{{ tool_calls }}{% endif %}";
        let f = write_fixture(
            &[pack_kv_int("llama.context_length", 8192), pack_kv_str("tokenizer.chat_template", tmpl)],
            1,
            3,
        );
        let meta = read_gguf_meta(f.path()).unwrap();
        assert_eq!(meta.supports_tools, Some(true));
        assert_eq!(meta.chat_template.as_deref(), Some(tmpl));
    }

    #[test]
    fn a_plain_template_means_fences() {
        let f = write_fixture(&[pack_kv_str("tokenizer.chat_template", "{{ messages }}")], 1, 3);
        assert_eq!(read_gguf_meta(f.path()).unwrap().supports_tools, Some(false));
    }

    #[test]
    fn both_markers_are_needed() {
        assert!(!template_supports_tools("a prompt about tools"));
        assert!(template_supports_tools("tools ... tool_calls"));
        assert!(template_supports_tools("TOOLS {} TOOL_CALLS"));
    }

    #[test]
    fn a_rerank_template_is_kept_apart() {
        let f = write_fixture(
            &[
                pack_kv_str("rerank.chat_template", "tools tool_calls"),
                pack_kv_str("rerank.rerank_template", "<query>{{query}}"),
            ],
            0,
            3,
        );
        let meta = read_gguf_meta(f.path()).unwrap();
        assert_eq!(meta.rerank_template.as_deref(), Some("<query>{{query}}"));
        assert_eq!(meta.supports_tools, Some(true));
        assert_eq!(meta.templates.len(), 2);
    }

    #[test]
    fn embedding_meta_reads_width_and_pooling() {
        let f = write_fixture(
            &[
                pack_kv_str("general.architecture", "bert"),
                pack_kv_str("general.basename", "nomic-embed-text-v1.5"),
                pack_kv_int("bert.embedding_length", 768),
                pack_kv_int("bert.pooling_type", 1),
            ],
            4,
            3,
        );
        let meta = read_embedding_meta(f.path()).unwrap();
        assert_eq!(meta.name.as_deref(), Some("nomic-embed-text-v1.5"));
        assert_eq!(meta.width, Some(768));
        assert_eq!(meta.pooling, Some(Pooling::Mean));
    }

    #[test]
    fn a_three_part_key_is_not_the_embedding_width() {
        let f = write_fixture(
            &[
                pack_kv_str("clip.has_vision_encoder", "yes"),
                pack_kv_int("clip.vision.embedding_length", 1024),
                pack_kv_int("llama.embedding_length", 512),
            ],
            1,
            3,
        );
        assert_eq!(read_embedding_meta(f.path()).unwrap().width, Some(512));
    }

    #[test]
    fn a_string_array_is_skipped_not_read() {
        // pack a string array KV by hand: key, type 9, elem 8, count 2.
        let mut kv = Vec::new();
        kv.extend_from_slice(&(5u64).to_le_bytes());
        kv.extend_from_slice(b"tok..");
        kv.extend_from_slice(&T_ARRAY.to_le_bytes());
        kv.extend_from_slice(&T_STRING.to_le_bytes());
        kv.extend_from_slice(&(2u64).to_le_bytes());
        for tok in ["a", "bc"] {
            kv.extend_from_slice(&(tok.len() as u64).to_le_bytes());
            kv.extend_from_slice(tok.as_bytes());
        }
        let f = write_fixture(&[kv, pack_kv_int("llama.context_length", 4096)], 0, 3);
        assert_eq!(read_gguf_meta(f.path()).unwrap().context_length, Some(4096));
    }

    #[test]
    fn an_unwalkable_value_type_keeps_what_was_read() {
        // key "weird", value type 42 (unknown), then enough bytes that the
        // file is not merely truncated.
        let mut kv2 = Vec::new();
        kv2.extend_from_slice(&(5u64).to_le_bytes());
        kv2.extend_from_slice(b"weird");
        kv2.extend_from_slice(&42u32.to_le_bytes());
        kv2.extend_from_slice(&0u64.to_le_bytes());
        let f = write_fixture(&[pack_kv_int("llama.context_length", 2048), kv2], 0, 3);
        let meta = read_gguf_meta(f.path()).unwrap();
        assert_eq!(meta.context_length, Some(2048));
        assert_eq!(meta.block_count, None);
    }

    #[test]
    fn a_file_with_nothing_read_before_an_unknown_type_fails() {
        let mut kv = Vec::new();
        kv.extend_from_slice(&(5u64).to_le_bytes());
        kv.extend_from_slice(b"weird");
        kv.extend_from_slice(&42u32.to_le_bytes());
        let f = write_fixture(&[kv], 0, 3);
        assert_eq!(read_gguf_meta(f.path()), Err(GgufError::UnsupportedValueType(42)));
    }

    #[test]
    fn not_a_gguf_file_is_named_as_such() {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        f.write_all(b"NOPE\x03\x00\x00\x00").unwrap();
        f.flush().unwrap();
        assert_eq!(read_gguf_meta(f.path()), Err(GgufError::NotGguf));
    }

    #[test]
    fn a_big_endian_version_is_unsupported_not_a_panic() {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        f.write_all(b"GGUF").unwrap();
        f.write_all(&3u32.to_be_bytes()).unwrap();
        f.write_all(&[0u8; 16]).unwrap();
        f.flush().unwrap();
        assert_eq!(read_gguf_meta(f.path()), Err(GgufError::UnsupportedVersion(0x0300_0000)));
    }

    #[test]
    fn a_truncated_file_is_a_truncation() {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        f.write_all(&pack_header(0, 3, 3)).unwrap();
        f.flush().unwrap();
        assert_eq!(read_gguf_meta(f.path()), Err(GgufError::Truncated));
    }

    #[test]
    fn an_oversized_template_is_cut_not_allocated() {
        let big = "x".repeat((TEMPLATE_CAP + 1000) as usize);
        let f = write_fixture(&[pack_kv_str("tokenizer.chat_template", &big)], 0, 3);
        let meta = read_gguf_meta(f.path()).unwrap();
        assert_eq!(meta.chat_template.as_ref().unwrap().len(), TEMPLATE_CAP as usize);
        assert_eq!(meta.supports_tools, Some(false));
    }

    #[test]
    fn the_kv_cache_estimate_is_layers_times_heads_times_dim() {
        let meta = GgufMeta {
            block_count: Some(32),
            head_count: Some(32),
            head_count_kv: Some(8),
            embedding_length: Some(4096),
            ..Default::default()
        };
        // head_dim = 4096 / 32 = 128; 2048 * 32 * 8 * 128 * 2 * 2 bytes.
        assert_eq!(kv_bytes_per_slot(&meta, 2048, "f16"), 2048 * 32 * 8 * 128 * 2 * 2);
        let estimate = VramEstimate {
            weights_bytes: 4 * 1024 * 1024 * 1024,
            kv_bytes_per_slot: kv_bytes_per_slot(&meta, 2048, "f16"),
            slots: 2,
        };
        assert_eq!(estimate.total_bytes(), 4 * 1024 * 1024 * 1024 + 2 * 2048 * 32 * 8 * 128 * 4);
        assert!(estimate.total_mib() > 4096);
    }

    #[test]
    fn cache_types_are_the_usual_four() {
        assert_eq!(cache_bytes_per_element("f32"), 4);
        assert_eq!(cache_bytes_per_element("f16"), 2);
        assert_eq!(cache_bytes_per_element("q8_0"), 1);
        assert_eq!(cache_bytes_per_element("q4_0"), 1);
        assert_eq!(cache_bytes_per_element("nonsense"), 2);
    }
}
