// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Pictures in a conversation: the message refers to them, the bytes live apart.
//!
//! A turn of the history is text. A picture in it is a short reference,
//! `![name](blob:HASH?type=image/png&size=8241&w=640&h=480)`, and its bytes are
//! in this module's store under their hash. A conversation that is saved keeps
//! its pictures as files beside its database ([`save`], [`load`]): the
//! database's server takes no request over 2 MB, and a file can be opened.
//!
//! Two readers turn a reference into something else, and nobody else has to
//! know the form: the model clients (an attached image, or a note for a model
//! that cannot read pictures) and the transcript (a preview card).
//!
//! The store in memory is bounded ([`CAPACITY`]): past it the pictures that
//! were not touched for the longest time go, and are read from their file again.

use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};

use regex::{Captures, Regex};

/// The largest picture a conversation takes, in bytes.
pub const MAX_BYTES: usize = 5 * 1024 * 1024;
/// The largest picture a conversation takes, in pixels: a small file can
/// unpack into gigabytes.
pub const MAX_PIXELS: u64 = 50_000_000;
/// How many bytes of pictures stay in memory.
pub const CAPACITY: usize = 128 * 1024 * 1024;
/// What a picture counts for when a history is measured in tokens.
pub const TOKENS: u64 = 1_000;

/// The folder a conversation's pictures are kept in, beside its database.
const FOLDER: &str = "pictures";
/// How a reference's address starts; the quick test before the expression.
const MARK: &str = "](blob:";

static REFERENCE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"!\[([^\[\]\r\n]*)\]\(blob:([0-9a-f]{64})\?type=(image/[a-z0-9.+-]+)&size=(\d{1,9})&w=(\d{1,6})&h=(\d{1,6})\)",
    )
    .expect("the picture reference expression")
});

/// One picture of a conversation, without its bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Picture {
    pub name: String,
    pub mime: String,
    pub size: u64,
    pub width: u32,
    pub height: u32,
    /// The bytes' BLAKE3 hash.
    pub blob: String,
}

impl Picture {
    /// The text that stands for this picture in a turn.
    pub fn reference(&self) -> String {
        format!(
            "![{}](blob:{}?type={}&size={}&w={}&h={})",
            self.name, self.blob, self.mime, self.size, self.width, self.height
        )
    }

    /// Whether it is made of pixels. A drawing (SVG) is text to a model.
    pub fn is_raster(&self) -> bool {
        self.mime != "image/svg+xml"
    }

    /// `image/png, 640 × 480`, without a size nobody knows.
    pub fn facts(&self) -> String {
        if self.width == 0 || self.height == 0 {
            self.mime.clone()
        } else {
            format!("{}, {} × {}", self.mime, self.width, self.height)
        }
    }

    fn of(found: &Captures<'_>) -> Self {
        let number = |at: usize| found[at].parse::<u32>().unwrap_or(0);
        Picture {
            name: found[1].to_string(),
            blob: found[2].to_string(),
            mime: found[3].to_string(),
            size: u64::from(number(4)),
            width: number(5),
            height: number(6),
        }
    }
}

/// The hash *bytes* are kept under.
pub fn hash(bytes: &[u8]) -> String {
    blake3::hash(bytes).to_hex().to_string()
}

/// What *bytes* are, read from the bytes and never from a file's name:
/// `(type, width, height)`. `None` when they are no picture Silk shows.
pub fn kind(bytes: &[u8]) -> Option<(&'static str, u32, u32)> {
    use imagesize::ImageType;
    if let Ok(kind) = imagesize::image_type(bytes) {
        let mime = match kind {
            ImageType::Png => "image/png",
            ImageType::Jpeg => "image/jpeg",
            ImageType::Gif => "image/gif",
            ImageType::Webp => "image/webp",
            _ => return None,
        };
        let size = imagesize::blob_size(bytes).ok()?;
        return Some((mime, u32::try_from(size.width).ok()?, u32::try_from(size.height).ok()?));
    }
    let text = std::str::from_utf8(bytes).ok()?;
    let (width, height) = svg_size(text)?;
    Some(("image/svg+xml", width, height))
}

/// Whether a file that starts with *head* is made of pixels.
pub fn looks_raster(head: &[u8]) -> bool {
    use imagesize::ImageType;
    matches!(
        imagesize::image_type(head),
        Ok(ImageType::Png | ImageType::Jpeg | ImageType::Gif | ImageType::Webp)
    )
}

/// The size an SVG states (0 × 0 when it states none); `None` when *text* is
/// not an SVG document.
fn svg_size(text: &str) -> Option<(u32, u32)> {
    static ATTRIBUTE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r#"\s(width|height|viewBox)\s*=\s*["']([^"']*)["']"#).expect("the size expression")
    });
    let mut rest = text.trim_start_matches('\u{feff}').trim_start();
    // Whatever may stand before the root element: the declaration, a doctype,
    // comments.
    loop {
        let end = if rest.starts_with("<?") {
            "?>"
        } else if rest.starts_with("<!--") {
            "-->"
        } else if rest.starts_with("<!") {
            ">"
        } else {
            break;
        };
        rest = rest[rest.find(end)? + end.len()..].trim_start();
    }
    let tag = rest.strip_prefix("<svg")?;
    if !tag.starts_with(|c: char| c.is_whitespace() || c == '>' || c == '/') {
        return None;
    }
    let tag = &tag[..tag.find('>')?];
    let pixels = |value: &str| {
        let value = value.trim().trim_end_matches("px");
        value.parse::<f64>().ok().filter(|v| *v > 0.0 && *v < 100_000.0).map(|v| v.round() as u32)
    };
    let (mut width, mut height, mut view) = (None, None, None);
    for found in ATTRIBUTE.captures_iter(tag) {
        match &found[1] {
            "width" => width = pixels(&found[2]),
            "height" => height = pixels(&found[2]),
            _ => {
                let mut parts = found[2].split([' ', ',']).filter(|p| !p.is_empty()).skip(2);
                view = parts.next().and_then(pixels).zip(parts.next().and_then(pixels));
            }
        }
    }
    Some(width.zip(height).or(view).unwrap_or((0, 0)))
}

/// *name* as a reference can carry it: the last part of a path, without the
/// characters that would end the reference or be escaped inside JSON.
fn plain_name(name: &str) -> String {
    let last = name.rsplit(['/', '\\']).next().unwrap_or(name);
    let clean: String = last
        .chars()
        .filter(|c| !c.is_control() && !matches!(c, '[' | ']' | '(' | ')' | '"'))
        .take(120)
        .collect();
    match clean.trim() {
        "" => "picture".to_string(),
        clean => clean.to_string(),
    }
}

/// Keep a picture; what refers to it. The refusal is a sentence for a person.
pub fn put(name: &str, bytes: &[u8]) -> Result<Picture, String> {
    if bytes.len() > MAX_BYTES {
        return Err(format!(
            "the picture is {:.1} MB; the limit is {} MB",
            bytes.len() as f64 / 1_048_576.0,
            MAX_BYTES / 1_048_576
        ));
    }
    let (mime, width, height) =
        kind(bytes).ok_or("not a picture Silk can show (PNG, JPEG, GIF, WebP or SVG)")?;
    if u64::from(width) * u64::from(height) > MAX_PIXELS {
        return Err(format!("the picture is {width} × {height}; that is too many pixels"));
    }
    let blob = hash(bytes);
    store().keep(&blob, bytes);
    Ok(Picture {
        name: plain_name(name),
        mime: mime.to_string(),
        size: bytes.len() as u64,
        width,
        height,
        blob,
    })
}

/// Keep *bytes* read back from a file under *blob*. `false`, and nothing
/// kept, when they are not the bytes that hash names.
pub fn hold(blob: &str, bytes: &[u8]) -> bool {
    let same = hash(bytes) == blob;
    if same {
        store().keep(blob, bytes);
    }
    same
}

/// Where *picture* is kept for the conversations in *database*.
pub fn file_of(database: &Path, picture: &Picture) -> PathBuf {
    let extension = match picture.mime.as_str() {
        "image/png" => "png",
        "image/jpeg" => "jpg",
        "image/gif" => "gif",
        "image/webp" => "webp",
        "image/svg+xml" => "svg",
        _ => "bin",
    };
    let folder = database.parent().unwrap_or(Path::new("."));
    folder.join(FOLDER).join(format!("{}.{extension}", picture.blob))
}

/// Write *picture* to its file for *database*, once. A picture that is not in
/// memory was written before, or is lost: neither is an error here.
pub fn save(database: &Path, picture: &Picture) -> std::io::Result<()> {
    let file = file_of(database, picture);
    let Some(bytes) = bytes(&picture.blob).filter(|_| !file.is_file()) else {
        return Ok(());
    };
    if let Some(folder) = file.parent() {
        std::fs::create_dir_all(folder)?;
    }
    // Whole or not at all: a half-written picture would never be tried again.
    let part = file.with_extension(format!("{}.part", std::process::id()));
    let written = std::fs::write(&part, bytes.as_slice()).and_then(|()| std::fs::rename(&part, &file));
    if written.is_err() {
        let _ = std::fs::remove_file(&part);
    }
    // Another run may have written the same picture in the meantime.
    if file.is_file() {
        Ok(())
    } else {
        written
    }
}

/// The bytes behind *blob*: from memory, or from *file*. A file that holds
/// anything else is not that picture.
pub fn load(file: &Path, blob: &str) -> Option<Arc<Vec<u8>>> {
    if let Some(bytes) = bytes(blob) {
        return Some(bytes);
    }
    let mut read = Vec::new();
    std::fs::File::open(file).ok()?.take(MAX_BYTES as u64 + 1).read_to_end(&mut read).ok()?;
    if hold(blob, &read) {
        bytes(blob)
    } else {
        None
    }
}

/// The bytes behind *blob*, when they are in memory.
pub fn bytes(blob: &str) -> Option<Arc<Vec<u8>>> {
    store().get(blob)
}

/// The pictures *text* refers to, in order.
pub fn find(text: &str) -> Vec<Picture> {
    if !text.contains(MARK) {
        return Vec::new();
    }
    REFERENCE.captures_iter(text).map(|found| Picture::of(&found)).collect()
}

/// *text* with every reference replaced by what *write* says.
pub fn replace(text: &str, mut write: impl FnMut(&Picture) -> String) -> String {
    if !text.contains(MARK) {
        return text.to_string();
    }
    REFERENCE.replace_all(text, |found: &Captures<'_>| write(&Picture::of(found))).into_owned()
}

/// A person's message without its references, and the pictures it had: they
/// are shown under the text.
pub fn take(text: &str) -> (String, Vec<Picture>) {
    let pictures = find(text);
    if pictures.is_empty() {
        return (text.to_string(), pictures);
    }
    (replace(text, |_| String::new()).trim_end().to_string(), pictures)
}

/// *text* with each reference as `[name]`, and the pictures it had: a tool's
/// answer, whose words around the picture must stay whole.
pub fn named(text: &str) -> (String, Vec<Picture>) {
    let pictures = find(text);
    (replace(text, |picture| format!("[{}]", picture.name)), pictures)
}

#[derive(Default)]
struct Store {
    /// The bytes, and when they were last used.
    kept: HashMap<String, (Arc<Vec<u8>>, u64)>,
    total: usize,
    clock: u64,
}

impl Store {
    fn keep(&mut self, blob: &str, bytes: &[u8]) {
        self.clock += 1;
        let now = self.clock;
        if let Some(entry) = self.kept.get_mut(blob) {
            entry.1 = now;
            return;
        }
        self.total += bytes.len();
        self.kept.insert(blob.to_string(), (Arc::new(bytes.to_vec()), now));
        while self.total > CAPACITY && self.kept.len() > 1 {
            let Some(oldest) =
                self.kept.iter().min_by_key(|(_, (_, used))| *used).map(|(key, _)| key.clone())
            else {
                break;
            };
            if let Some((gone, _)) = self.kept.remove(&oldest) {
                self.total -= gone.len();
            }
        }
    }

    fn get(&mut self, blob: &str) -> Option<Arc<Vec<u8>>> {
        self.clock += 1;
        let now = self.clock;
        let entry = self.kept.get_mut(blob)?;
        entry.1 = now;
        Some(entry.0.clone())
    }
}

fn store() -> MutexGuard<'static, Store> {
    static STORE: LazyLock<Mutex<Store>> = LazyLock::new(Mutex::default);
    STORE.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// A one-pixel PNG for tests.
#[cfg(any(test, feature = "testing"))]
pub const ONE_PIXEL: &[u8] = &[
    0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 0x0D, b'I', b'H', b'D', b'R', 0, 0, 0, 1, 0, 0,
    0, 1, 8, 6, 0, 0, 0, 0x1F, 0x15, 0xC4, 0x89, 0, 0, 0, 0x0D, b'I', b'D', b'A', b'T', 0x78, 0x9C, 0x63,
    0xF8, 0xCF, 0xC0, 0xF0, 0x1F, 0, 5, 0, 1, 0xFF, 0x89, 0x99, 0x3D, 0x1D, 0, 0, 0, 0, b'I', b'E', b'N',
    b'D', 0xAE, 0x42, 0x60, 0x82,
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_reference_reads_back_as_the_picture_it_was_made_from() {
        let picture = put("C:\\shots\\a [1](x)\"\n.png", ONE_PIXEL).unwrap();
        assert_eq!(picture.name, "a 1x.png");
        assert_eq!((picture.mime.as_str(), picture.width, picture.height), ("image/png", 1, 1));
        let text = format!("look at\n{} please", picture.reference());
        assert_eq!(find(&text), std::slice::from_ref(&picture));
        assert_eq!(bytes(&picture.blob).unwrap().as_slice(), ONE_PIXEL);
        // Inside a tool's JSON answer it is still the same reference.
        let answer = serde_json::json!({"picture": picture.reference()}).to_string();
        assert_eq!(find(&answer), [picture]);
        assert_eq!(named(&answer).0, r#"{"picture":"[a 1x.png]"}"#);
    }

    #[test]
    fn a_message_loses_its_references_and_ordinary_links_stay() {
        let picture = put("a.png", ONE_PIXEL).unwrap();
        let text = format!("What is this?\n\n{}\n{}", picture.reference(), picture.reference());
        let (said, pictures) = take(&text);
        assert_eq!(said, "What is this?");
        assert_eq!(pictures.len(), 2);
        let other = "![logo](https://example.org/a.png) and ![x](blob:short)";
        assert_eq!(take(other), (other.to_string(), Vec::new()));
    }

    #[test]
    fn the_type_comes_from_the_bytes() {
        assert_eq!(kind(b"just text"), None);
        assert_eq!(kind(b"<html><svg/></html>"), None);
        assert_eq!(kind(b"<svgfoo>"), None);
        let drawing =
            b"<?xml version=\"1.0\"?>\n<!-- made by hand -->\n<svg viewBox=\"0 0 64.4 32\"><g/></svg>";
        assert_eq!(kind(drawing), Some(("image/svg+xml", 64, 32)));
        assert_eq!(kind(b"<svg width='120px' height='80'>"), Some(("image/svg+xml", 120, 80)));
        assert_eq!(kind(b"<svg width='100%'></svg>"), Some(("image/svg+xml", 0, 0)));
        assert!(put("a.png", b"no picture").unwrap_err().contains("PNG"));
        assert!(put("a.png", &vec![0; MAX_BYTES + 1]).unwrap_err().contains("limit is 5 MB"));
    }

    #[test]
    fn only_the_right_bytes_are_kept_under_a_hash() {
        let blob = hash(b"one");
        assert!(!hold(&blob, b"two"));
        assert!(bytes(&blob).is_none());
        assert!(hold(&blob, b"one"));
        assert_eq!(bytes(&blob).unwrap().as_slice(), b"one");
    }

    #[test]
    fn a_saved_picture_is_read_back_and_a_changed_file_is_not() {
        let folder = tempfile::tempdir().unwrap();
        let database = folder.path().join("session.okf");
        let mut data = ONE_PIXEL.to_vec();
        data.extend(b"only this test's");
        let picture = put("a.png", &data).unwrap();
        save(&database, &picture).unwrap();
        save(&database, &picture).unwrap();
        let file = file_of(&database, &picture);
        assert_eq!(std::fs::read(&file).unwrap(), data);
        assert_eq!(std::fs::read_dir(file.parent().unwrap()).unwrap().count(), 1, "nothing half-written");

        let elsewhere = hash(b"other bytes");
        assert!(load(&file, &elsewhere).is_none());
        store().kept.remove(&picture.blob);
        assert_eq!(load(&file, &picture.blob).unwrap().as_slice(), data);
    }

    #[test]
    fn a_full_store_drops_what_was_not_used_for_longest() {
        let mut store = Store::default();
        let block = vec![0u8; CAPACITY / 2];
        store.keep("a", &block);
        store.keep("b", &block);
        assert!(store.get("a").is_some());
        store.keep("c", &block);
        assert!(store.get("b").is_none(), "b was used least recently");
        assert!(store.get("a").is_some() && store.get("c").is_some());
        assert_eq!(store.total, CAPACITY);
    }
}
