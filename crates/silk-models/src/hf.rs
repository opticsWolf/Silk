// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The Hugging Face cache and the Hub (SILK_RUST_PLAN §10.4, Python
//! `hf_cache.py` and `hf_hub.py`).
//!
//! **Reading the cache touches no network.** A hub cache holds one directory
//! per repository (`models--org--name/`), content-addressed `blobs/`, the
//! pinned commit in `refs/main`, and a `snapshots/<commit>/` tree of links
//! or copies. Listing what is already on disk needs no Hub client, and on an
//! air-gapped machine that is the whole point.
//!
//! **A download is never implicit.** Per the "explicit permission" rule, a
//! download runs only when a person pressed *Download* on the HF Download
//! node; the node shows the file name, its size and where it comes from
//! first. Everything here is the machinery behind that button: resolve
//! `org/name:file.gguf@rev`, resume with an HTTP range request, verify the
//! SHA-256 the LFS pointer names, and say what went wrong in terms of the
//! thing to change.
//!
//! The token is a *name* (D22), resolved by the caller, never stored here.

use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

/// Suffixes that count as model weights for the file picker.
pub const WEIGHT_SUFFIXES: [&str; 7] = [".safetensors", ".bin", ".gguf", ".onnx", ".pt", ".pth", ".ckpt"];

/// One file inside a snapshot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CachedFile {
    /// The repo-relative name.
    pub name: String,
    /// Where it actually is on disk (a link target or a copy).
    pub path: PathBuf,
    pub size: u64,
}

impl CachedFile {
    /// Whether this is one shard of a split file
    /// (`model-00001-of-00004.safetensors`), which sorts behind a whole
    /// file.
    pub fn is_shard(&self) -> bool {
        is_shard_name(&self.name)
    }

    pub fn is_weights(&self) -> bool {
        let low = self.name.to_ascii_lowercase();
        WEIGHT_SUFFIXES.iter().any(|suffix| low.ends_with(suffix))
    }
}

fn is_shard_name(name: &str) -> bool {
    // `model-00001-of-00004.safetensors`: digits, `-of-`, a count.
    let Some(position) = name.find("-of-") else { return false };
    let head = name[..position].rsplit('-').next().unwrap_or("");
    let tail: String = name[position + 4..].chars().take_while(|c| c.is_ascii_digit()).collect();
    !head.is_empty() && head.chars().all(|c| c.is_ascii_digit()) && !tail.is_empty()
}

/// One `models--*` directory: display id, directory, revision, weight files.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CachedRepo {
    /// `org/name`.
    pub repo_id: String,
    pub repo_dir: PathBuf,
    /// The commit hash, `refs/main` preferred.
    pub revision: Option<String>,
    /// Whether `refs/main` pinned it, rather than the snapshots listing.
    pub via_ref: bool,
    pub files: Vec<CachedFile>,
    /// A plain folder rather than a hub layout (`loose`).
    pub loose: bool,
}

impl CachedRepo {
    /// The GGUF files, which is what a loader picker offers.
    pub fn ggufs(&self) -> Vec<&CachedFile> {
        self.files.iter().filter(|f| f.name.to_ascii_lowercase().ends_with(".gguf")).collect()
    }

    /// The weight files, shards last.
    pub fn weights(&self) -> Vec<&CachedFile> {
        let mut files: Vec<&CachedFile> = self.files.iter().filter(|f| f.is_weights()).collect();
        files.sort_by_key(|f| (f.is_shard(), f.name.clone()));
        files
    }

    /// The first file whose name contains `needle`, case-insensitively.
    pub fn find(&self, needle: &str) -> Option<&CachedFile> {
        let needle = needle.to_ascii_lowercase();
        self.files.iter().find(|f| f.name.to_ascii_lowercase().contains(&needle))
    }
}

/// The hub directory by huggingface_hub's documented precedence: env, then
/// `HF_HOME/hub`, then the XDG cache, then `~/.cache/huggingface/hub`.
///
/// Returns the first *existing* candidate; otherwise the platform default
/// with `" (missing)"` after its source, so a caller can say so rather than
/// showing an empty picker with no explanation.
pub fn default_cache_dir() -> (PathBuf, String) {
    let home = std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(PathBuf::from)
        .unwrap_or_default();
    let xdg = std::env::var_os("XDG_CACHE_HOME").map(PathBuf::from).unwrap_or_default();
    let mut candidates: Vec<(String, PathBuf)> = Vec::new();
    for name in ["HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"] {
        if let Some(value) = std::env::var_os(name) {
            if !value.is_empty() {
                candidates.push((format!("env:{name}"), PathBuf::from(value)));
            }
        }
    }
    if let Some(value) = std::env::var_os("HF_HOME") {
        if !value.is_empty() {
            candidates.push(("env:HF_HOME".into(), PathBuf::from(value).join("hub")));
        }
    }
    if !xdg.as_os_str().is_empty() {
        candidates.push(("env:XDG_CACHE_HOME".into(), xdg.join("huggingface").join("hub")));
    }
    candidates.push(("default".into(), home.join(".cache").join("huggingface").join("hub")));
    for (source, path) in &candidates {
        if path.is_dir() {
            return (path.clone(), source.clone());
        }
    }
    candidates
        .pop()
        .map(|(source, path)| (path, format!("{source} (missing)")))
        .expect("the default is always a candidate")
}

/// Scan a hub directory: one entry per cached repository.
///
/// A directory that is not a `models--*` name is offered as a `loose` folder
/// when it holds weights directly, because people do drop a GGUF into a
/// folder and expect the picker to see it.
pub fn scan_cache(dir: &Path) -> Vec<CachedRepo> {
    let Ok(entries) = std::fs::read_dir(dir) else { return Vec::new() };
    let mut repos = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().to_string();
        if let Some(repo_id) = name.strip_prefix("models--") {
            repos.push(read_repo(&repo_id.replace("--", "/"), &path));
            continue;
        }
        let loose = read_files(&path, &path);
        if !loose.is_empty() {
            repos.push(CachedRepo {
                repo_id: name,
                repo_dir: path.clone(),
                revision: None,
                via_ref: false,
                files: loose,
                loose: true,
            });
        }
    }
    repos.sort_by(|a, b| a.repo_id.cmp(&b.repo_id));
    repos
}

fn read_repo(repo_id: &str, repo_dir: &Path) -> CachedRepo {
    let mut revision = None;
    let mut via_ref = false;
    if let Ok(text) = std::fs::read_to_string(repo_dir.join("refs").join("main")) {
        let pinned = text.trim().to_string();
        if !pinned.is_empty() {
            revision = Some(pinned);
            via_ref = true;
        }
    }
    let snapshots = repo_dir.join("snapshots");
    let mut files = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&snapshots) {
        // Prefer the pinned revision; otherwise the newest snapshot.
        let mut dirs: Vec<PathBuf> = entries.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
        dirs.sort();
        if let Some(pinned) = &revision {
            if !dirs.iter().any(|d| d.file_name().map(|n| n.to_string_lossy() == *pinned).unwrap_or(false)) {
                revision = None;
            }
        }
        if revision.is_none() {
            revision = dirs.last().and_then(|d| d.file_name().map(|n| n.to_string_lossy().to_string()));
        }
        if let Some(dir) = revision
            .as_ref()
            .and_then(|rev| {
                dirs.iter().find(|d| d.file_name().map(|n| n.to_string_lossy() == *rev).unwrap_or(false))
            })
            .or_else(|| dirs.last())
        {
            files = read_files(dir, repo_dir);
        }
    }
    CachedRepo {
        repo_id: repo_id.to_string(),
        repo_dir: repo_dir.to_path_buf(),
        revision,
        via_ref,
        files,
        loose: false,
    }
}

fn read_files(root: &Path, _repo_dir: &Path) -> Vec<CachedFile> {
    let mut files = Vec::new();
    walk(root, root, &mut files, 0);
    files.sort_by(|a, b| a.name.cmp(&b.name));
    files
}

fn walk(root: &Path, dir: &Path, files: &mut Vec<CachedFile>, depth: usize) {
    if depth > 6 || files.len() > 5000 {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(metadata) = std::fs::metadata(&path) else { continue };
        if metadata.is_dir() {
            walk(root, &path, files, depth + 1);
            continue;
        }
        let name = path.strip_prefix(root).unwrap_or(&path).to_string_lossy().replace('\\', "/");
        if is_hub_metadata(&name) {
            continue;
        }
        files.push(CachedFile { name, path, size: metadata.len() });
    }
}

fn is_hub_metadata(name: &str) -> bool {
    name.ends_with(".metadata") || name == ".gitattributes" || name == "README.md"
}

// -- the Hub ----------------------------------------------------------------

/// The public Hub. A [`HubRef`] may name another one (a mirror, a test's
/// server), which is why every URL is built from the reference's own base.
pub const HUB_BASE: &str = "https://huggingface.co";

/// `org/name:file.gguf@rev`, as a person types it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HubRef {
    pub repo: String,
    /// The file, when the reference named one.
    pub file: Option<String>,
    pub revision: Option<String>,
    /// Where the Hub is: [`HUB_BASE`] unless a caller says otherwise.
    ///
    /// Part of the reference rather than a global so a test can point at its
    /// own loopback server, and a person at a mirror: the routes below are
    /// built from it, and nothing here reaches the public Hub behind a caller's
    /// back.
    pub base: String,
}

impl HubRef {
    /// `org/name` for a URL.
    pub fn id(&self) -> &str {
        &self.repo
    }

    /// The same reference on another Hub (`"http://127.0.0.1:8080"`).
    #[must_use]
    pub fn at(mut self, base: impl Into<String>) -> Self {
        self.base = base.into().trim_end_matches('/').to_string();
        self
    }

    /// The URL of one file on the Hub, at a revision.
    pub fn file_url(&self, file: &str) -> String {
        let revision = self.revision.as_deref().unwrap_or("main");
        format!("{}/{}/resolve/{}/{}", self.base, self.repo, revision, file)
    }

    /// The URL of the repository's file listing, with sizes and digests.
    ///
    /// `?blobs=true` is what makes `siblings[].size` and `siblings[].lfs.oid`
    /// appear: without it a listing is names and nothing a download can verify.
    /// The revision route also answers that revision's commit `sha`, which is
    /// the cache's snapshot folder.
    pub fn api_url(&self) -> String {
        let route = match &self.revision {
            Some(revision) => format!("{}/api/models/{}/revision/{revision}", self.base, self.repo),
            None => format!("{}/api/models/{}", self.base, self.repo),
        };
        format!("{route}?blobs=true")
    }
}

/// Parse `org/name:file.gguf@rev`. Every part but the repository is
/// optional, and a Windows drive letter is not a revision (`C:\...`).
pub fn parse_ref(text: &str) -> Result<HubRef, String> {
    let text = text.trim();
    if text.is_empty() {
        return Err(
            "a Hugging Face reference is required, for example bartowski/Qwen3-8B-GGUF:Q4_K_M.gguf".into()
        );
    }
    let (left, revision) = match text.rsplit_once('@') {
        Some((left, rev)) if !rev.is_empty() && !rev.contains('/') => (left, Some(rev.to_string())),
        _ => (text, None),
    };
    let (repo, file) = match left.split_once(':') {
        Some((repo, file)) if !file.is_empty() => (repo, Some(file.to_string())),
        _ => (left, None),
    };
    let repo = repo.trim_matches('/');
    let parts: Vec<&str> = repo.split('/').filter(|p| !p.is_empty()).collect();
    if parts.len() != 2 {
        return Err(format!(
            "'{repo}' is not a repository id: it must be 'org/name', as in bartowski/Qwen3-8B-GGUF"
        ));
    }
    Ok(HubRef { repo: parts.join("/"), file, revision, base: HUB_BASE.to_string() })
}

/// One file of a repository, as the Hub's listing names it.
///
/// `size` and `sha256` are optional because the Hub reports them only under
/// `?blobs=true`, and a file uploaded without git-LFS has neither.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RepoFile {
    /// The repo-relative name (`model-00001-of-00002.safetensors`).
    pub name: String,
    pub size: Option<u64>,
    /// The git-LFS SHA-256, when the file is stored as a pointer.
    pub sha256: Option<String>,
}

impl RepoFile {
    /// Whether this is a model weight, rather than an index or a config file.
    pub fn is_weights(&self) -> bool {
        let low = self.name.to_ascii_lowercase();
        WEIGHT_SUFFIXES.iter().any(|suffix| low.ends_with(suffix))
    }

    /// One shard of a split file, which is unloadable without its index.
    pub fn is_shard(&self) -> bool {
        is_shard_name(&self.name)
    }
}

/// One repository's files at one revision, and the commit they are pinned to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RepoListing {
    pub files: Vec<RepoFile>,
    /// The commit a download's snapshot folder is named after.
    pub pinned: String,
}

/// One repository in a search answer.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HubHit {
    /// `org/name`.
    pub id: String,
    pub downloads: u64,
    pub likes: u64,
    /// The Hub's pipeline tag (`text-generation`, `sentence-similarity`, …).
    pub pipeline: String,
}

/// One repository's files at one revision: `GET {ref.api_url()}`.
///
/// The listing is what a download *chooses* from, so it is also what reports a
/// gated repository, a wrong id or a revision that does not exist — as a
/// sentence naming the URL, because that is the thing to change. `pinned` is the
/// commit the listing answers with: the hub cache names its snapshot folder
/// after it, so a `main` that moves does not silently change what a graph loads.
pub async fn list_repo_files(
    client: &reqwest::Client,
    r: &HubRef,
    token: Option<&str>,
) -> Result<RepoListing, DownloadError> {
    let url = r.api_url();
    let answer = get_json(client, &url, token).await?;
    let Some(siblings) = answer.get("siblings").and_then(serde_json::Value::as_array) else {
        return Err(DownloadError::Http(format!(
            "{url} answered no `siblings` list: that is not a repository's file listing"
        )));
    };
    let mut files = Vec::with_capacity(siblings.len());
    for sibling in siblings {
        let Some(name) = sibling.get("rfilename").and_then(serde_json::Value::as_str) else {
            continue;
        };
        let lfs = sibling.get("lfs");
        let size = sibling
            .get("size")
            .and_then(serde_json::Value::as_u64)
            .or_else(|| lfs.and_then(|lfs| lfs.get("size")).and_then(serde_json::Value::as_u64));
        let sha256 = lfs
            .and_then(|lfs| lfs.get("oid"))
            .and_then(serde_json::Value::as_str)
            .filter(|oid| oid.len() == 64 && oid.chars().all(|c| c.is_ascii_hexdigit()))
            .map(str::to_ascii_lowercase);
        files.push(RepoFile { name: name.to_string(), size, sha256 });
    }
    files.sort_by(|left, right| left.name.cmp(&right.name));
    let pinned = answer
        .get("sha")
        .and_then(serde_json::Value::as_str)
        .filter(|sha| !sha.is_empty())
        .map(str::to_string)
        .or_else(|| r.revision.clone())
        .unwrap_or_else(|| "main".to_string());
    Ok(RepoListing { files, pinned })
}

/// Search the Hub's public index: `GET {base}/api/models?search=…&limit=…`.
///
/// The index answers `[{id, downloads, likes, pipeline_tag}]` in its own order.
/// `limit` is the page size, so a search button asks for what it can show
/// rather than paging through the Hub's whole index.
pub async fn search_repos(
    client: &reqwest::Client,
    base: &str,
    query: &str,
    limit: usize,
    token: Option<&str>,
) -> Result<Vec<HubHit>, DownloadError> {
    let query = query.trim();
    if query.is_empty() {
        return Err(DownloadError::Http(
            "a search needs words: the Hub's index matches on the repository's name".into(),
        ));
    }
    let url = format!(
        "{}/api/models?search={}&limit={}",
        base.trim_end_matches('/'),
        percent_encode(query),
        limit.max(1)
    );
    let answer = get_json(client, &url, token).await?;
    let rows = answer.as_array().cloned().unwrap_or_default();
    Ok(rows
        .iter()
        .filter_map(|row| {
            Some(HubHit {
                id: row.get("id").and_then(serde_json::Value::as_str)?.to_string(),
                downloads: row.get("downloads").and_then(serde_json::Value::as_u64).unwrap_or(0),
                likes: row.get("likes").and_then(serde_json::Value::as_u64).unwrap_or(0),
                pipeline: row
                    .get("pipeline_tag")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("")
                    .to_string(),
            })
        })
        .collect())
}

/// One `GET`, with the token when there is one and the Hub's refusal as a
/// sentence about the URL a person can check.
async fn get_json(
    client: &reqwest::Client,
    url: &str,
    token: Option<&str>,
) -> Result<serde_json::Value, DownloadError> {
    let mut request = client.get(url);
    if let Some(token) = token {
        request = request.header("Authorization", format!("Bearer {token}"));
    }
    let response =
        request.send().await.map_err(|e| DownloadError::Http(format!("could not reach {url}: {e}")))?;
    let status = response.status();
    if !status.is_success() {
        return Err(DownloadError::Http(match status.as_u16() {
            401 | 403 => format!(
                "{url} refused the request ({}). If this repository is gated, set the token that \
                 holds it and try again.",
                status.as_u16()
            ),
            404 => format!("{url} does not exist: check the repository id and the revision."),
            other => format!("{url} answered {other}"),
        }));
    }
    response.json().await.map_err(|e| DownloadError::Http(format!("{url} did not answer JSON: {e}")))
}

/// Percent-encode a search query, keeping the characters a repository name has.
fn percent_encode(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for byte in text.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' | b'/' => {
                out.push(byte as char)
            }
            b' ' => out.push('+'),
            other => out.push_str(&format!("%{other:02X}")),
        }
    }
    out
}

/// `4212345678` → `"3.9 GB"`, the file picker's way of saying a size.
pub fn describe_size(size: u64) -> String {
    let mut value = size as f64;
    let mut unit = "B";
    for next in ["B", "KB", "MB", "GB", "TB"] {
        unit = next;
        if value < 1024.0 || next == "TB" {
            break;
        }
        value /= 1024.0;
    }
    match unit {
        "B" => format!("{size} B"),
        other => format!("{value:.1} {other}"),
    }
}

/// The SHA-256 a git-LFS pointer names, or `None` when the text is not one.
pub fn lfs_sha256(pointer: &str) -> Option<String> {
    let mut version_ok = false;
    let mut oid = None;
    for line in pointer.lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("version ") {
            version_ok = rest.trim().starts_with("https://git-lfs");
        } else if let Some(rest) = line.strip_prefix("oid sha256:") {
            let hash = rest.trim();
            if hash.len() == 64 && hash.chars().all(|c| c.is_ascii_hexdigit()) {
                oid = Some(hash.to_ascii_lowercase());
            }
        }
    }
    if version_ok {
        oid
    } else {
        None
    }
}

/// The SHA-256 of a file, lower-case hex.
pub fn sha256_file(path: &Path) -> std::io::Result<String> {
    use std::io::Read;
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1024 * 1024];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(hex(&hasher.finalize()))
}

fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

/// What one download produced.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DownloadReport {
    pub path: PathBuf,
    pub bytes: u64,
    pub sha256: Option<String>,
    /// Bytes already present when the download started (a resumed one).
    pub resumed_from: u64,
}

/// How a download ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DownloadError {
    /// The request failed (no network, refused, a bad token).
    Http(String),
    /// The bytes arrived and did not match the digest the Hub named. The
    /// partial file is removed: a corrupt cache entry is worse than none.
    Checksum { expected: String, actual: String },
    /// The local file could not be written.
    Io(String),
}

impl std::fmt::Display for DownloadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DownloadError::Http(message) => f.write_str(message),
            DownloadError::Checksum { expected, actual } => write!(
                f,
                "the downloaded file does not match its SHA-256 (expected {expected}, got {actual}); \
it was removed. Try the download again."
            ),
            DownloadError::Io(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for DownloadError {}

/// SHA-256 of a file on a blocking thread: a GGUF is gigabytes, and hashing
/// it on the runtime would stall every other task.
async fn hash_off_thread(path: std::path::PathBuf) -> Result<String, DownloadError> {
    tokio::task::spawn_blocking(move || sha256_file(&path))
        .await
        .map_err(|e| DownloadError::Io(e.to_string()))?
        .map_err(|e| DownloadError::Io(e.to_string()))
}

/// Download one file, resuming what is already there.
///
/// `expected_sha256` is the digest from the LFS pointer; when it is `None`
/// the file is kept as it arrives and the report says the digest is unknown
/// (some files are small enough that the Hub serves them directly).
///
/// A partial is only resumed **against a digest**. Without one an offset
/// taken from a `.part` left by another file (or another revision) would be
/// spliced into these bytes and nothing could tell: so the partial is
/// discarded and the download starts from 0.
///
/// A `.part` that is already the whole file is not a range the server can
/// answer: it replies `416 Range Not Satisfiable`. That is not an error —
/// the crash that left it there happened between the last flush and the
/// rename. The partial is hashed; when it matches the digest it is renamed
/// into place, and when it does not it is deleted and the file is fetched
/// from the start, once.
pub async fn download(
    http: &reqwest::Client,
    url: &str,
    destination: &Path,
    token: Option<&str>,
    expected_sha256: Option<&str>,
    mut progress: impl FnMut(u64, Option<u64>),
) -> Result<DownloadReport, DownloadError> {
    if let Some(parent) = destination.parent() {
        std::fs::create_dir_all(parent).map_err(|e| DownloadError::Io(e.to_string()))?;
    }
    // A finished file whose digest matches is not fetched again.
    if let (Some(expected), true) = (expected_sha256, destination.is_file()) {
        let actual = hash_off_thread(destination.to_path_buf()).await?;
        if expected.eq_ignore_ascii_case(&actual) {
            let bytes = std::fs::metadata(destination).map(|m| m.len()).unwrap_or(0);
            return Ok(DownloadReport {
                path: destination.to_path_buf(),
                bytes,
                sha256: Some(actual),
                resumed_from: bytes,
            });
        }
    }
    // `<name>.<ext>.part`, not `with_extension`: `model.gguf` and
    // `model.safetensors` in one folder must not share `model.part`.
    let mut partial_name = destination.as_os_str().to_os_string();
    partial_name.push(".part");
    let partial = std::path::PathBuf::from(partial_name);
    let mut already = std::fs::metadata(&partial).map(|m| m.len()).unwrap_or(0);
    if already > 0 && expected_sha256.is_none() {
        // Nothing could verify a resume, so do not attempt one.
        let _ = std::fs::remove_file(&partial);
        already = 0;
    }

    // One `continue` at most: a 416 is answered by starting over once, and
    // the second request carries no range, so it cannot produce another.
    loop {
        let mut request = http.get(url);
        if let Some(token) = token {
            request = request.header("Authorization", format!("Bearer {token}"));
        }
        if already > 0 {
            request = request.header("Range", format!("bytes={already}-"));
        }
        let response =
            request.send().await.map_err(|e| DownloadError::Http(format!("could not reach {url}: {e}")))?;
        let status = response.status();
        if status.as_u16() == 416 && already > 0 {
            // The partial is already the whole file (or longer than it):
            // there is no range left to ask for.
            if let Some(expected) = expected_sha256 {
                let actual = hash_off_thread(partial.clone()).await?;
                if expected.eq_ignore_ascii_case(&actual) {
                    std::fs::rename(&partial, destination).map_err(|e| DownloadError::Io(e.to_string()))?;
                    return Ok(DownloadReport {
                        path: destination.to_path_buf(),
                        bytes: already,
                        sha256: Some(actual),
                        resumed_from: already,
                    });
                }
            }
            let _ = std::fs::remove_file(&partial);
            already = 0;
            continue;
        }
        if !status.is_success() && status.as_u16() != 206 {
            if matches!(status.as_u16(), 401 | 403) {
                return Err(DownloadError::Http(format!(
                    "{url} refused the request ({}). If this repository is gated, set the token that \
holds it and try again.",
                    status.as_u16()
                )));
            }
            return Err(DownloadError::Http(format!("{url} answered {}", status.as_u16())));
        }
        let resumed_from = if status.as_u16() == 206 { already } else { 0 };
        let total = response.content_length().map(|length| length + resumed_from);

        use futures::StreamExt;
        let mut file = if resumed_from > 0 {
            std::fs::OpenOptions::new()
                .append(true)
                .open(&partial)
                .map_err(|e| DownloadError::Io(e.to_string()))?
        } else {
            std::fs::File::create(&partial).map_err(|e| DownloadError::Io(e.to_string()))?
        };
        use std::io::Write;
        let mut written = resumed_from;
        let mut body = response.bytes_stream();
        while let Some(chunk) = body.next().await {
            let chunk =
                chunk.map_err(|e| DownloadError::Http(format!("the download stopped mid-file: {e}")))?;
            file.write_all(&chunk).map_err(|e| DownloadError::Io(e.to_string()))?;
            written += chunk.len() as u64;
            progress(written, total);
        }
        file.flush().map_err(|e| DownloadError::Io(e.to_string()))?;
        drop(file);

        let actual = hash_off_thread(partial.clone()).await?;
        if let Some(expected) = expected_sha256 {
            if !expected.eq_ignore_ascii_case(&actual) {
                let _ = std::fs::remove_file(&partial);
                return Err(DownloadError::Checksum { expected: expected.to_string(), actual });
            }
        }
        std::fs::rename(&partial, destination).map_err(|e| DownloadError::Io(e.to_string()))?;
        return Ok(DownloadReport {
            path: destination.to_path_buf(),
            bytes: written,
            sha256: Some(actual),
            resumed_from,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    #[test]
    fn a_ref_reads_repo_file_and_revision() {
        let parsed = parse_ref("bartowski/Qwen3-8B-GGUF:Q4_K_M.gguf@main").unwrap();
        assert_eq!(parsed.repo, "bartowski/Qwen3-8B-GGUF");
        assert_eq!(parsed.file.as_deref(), Some("Q4_K_M.gguf"));
        assert_eq!(parsed.revision.as_deref(), Some("main"));
        assert_eq!(parsed.base, HUB_BASE, "a typed reference is the public Hub");
        assert_eq!(
            parsed.file_url("Q4_K_M.gguf"),
            "https://huggingface.co/bartowski/Qwen3-8B-GGUF/resolve/main/Q4_K_M.gguf"
        );
        // The listing asks for sizes and digests, on the revision's own route.
        assert_eq!(
            parsed.api_url(),
            "https://huggingface.co/api/models/bartowski/Qwen3-8B-GGUF/revision/main?blobs=true"
        );
        assert_eq!(
            parse_ref("org/name").unwrap().api_url(),
            "https://huggingface.co/api/models/org/name?blobs=true"
        );
    }

    #[test]
    fn a_ref_can_point_at_another_hub_and_its_urls_follow() {
        let local = parse_ref("org/name:model.gguf@abc").unwrap().at("http://127.0.0.1:8080/");
        assert_eq!(local.base, "http://127.0.0.1:8080", "a trailing slash is not part of a base");
        assert_eq!(local.file_url("model.gguf"), "http://127.0.0.1:8080/org/name/resolve/abc/model.gguf");
        assert_eq!(local.api_url(), "http://127.0.0.1:8080/api/models/org/name/revision/abc?blobs=true");
    }

    /// A Hub file, as the listing names it: a weight, a shard and a companion.
    #[test]
    fn a_listed_file_is_read_as_a_weight_or_a_shard() {
        let weight = RepoFile { name: "Q4_K_M.gguf".into(), ..RepoFile::default() };
        assert!(weight.is_weights());
        assert!(!weight.is_shard());
        let shard = RepoFile { name: "model-00001-of-00002.safetensors".into(), ..RepoFile::default() };
        assert!(shard.is_weights());
        assert!(shard.is_shard());
        let config = RepoFile { name: "config.json".into(), ..RepoFile::default() };
        assert!(!config.is_weights());
    }

    #[test]
    fn a_size_is_said_the_way_a_person_reads_it() {
        assert_eq!(describe_size(0), "0 B");
        assert_eq!(describe_size(999), "999 B");
        assert_eq!(describe_size(1024), "1.0 KB");
        assert_eq!(describe_size(4212345678), "3.9 GB");
    }

    #[test]
    fn a_bare_repo_and_a_revision_are_both_fine() {
        assert_eq!(parse_ref("org/name").unwrap().file, None);
        assert_eq!(parse_ref("org/name@abc123").unwrap().revision.as_deref(), Some("abc123"));
        assert_eq!(parse_ref("org/name:file.gguf").unwrap().revision, None);
        let error = parse_ref("just-a-name").unwrap_err();
        assert!(error.contains("org/name"), "{error}");
        assert!(parse_ref("").is_err());
    }

    #[test]
    fn an_lfs_pointer_names_its_digest() {
        let pointer = "version https://git-lfs.github.com/spec/v1\n\
oid sha256:4d7a214614ab2935c943f9e0ff69d22eadbb8f32b1258daaa5e2ca24d17e2393\n\
size 12345\n";
        assert_eq!(
            lfs_sha256(pointer).as_deref(),
            Some("4d7a214614ab2935c943f9e0ff69d22eadbb8f32b1258daaa5e2ca24d17e2393")
        );
        assert_eq!(lfs_sha256("version https://git-lfs.github.com/spec/v1\noid sha256:short"), None);
        assert_eq!(lfs_sha256("a plain file"), None);
    }

    #[test]
    fn a_sha256_is_the_hex_everyone_else_writes() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("f.bin");
        std::fs::write(&path, b"abc").unwrap();
        assert_eq!(
            sha256_file(&path).unwrap(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn a_hub_layout_is_read_with_the_pinned_revision() {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().join("models--org--name");
        std::fs::create_dir_all(repo.join("refs")).unwrap();
        std::fs::create_dir_all(repo.join("blobs")).unwrap();
        std::fs::write(repo.join("blobs").join("abc"), b"weights").unwrap();
        std::fs::write(repo.join("refs").join("main"), "abc123\n").unwrap();
        let snapshot = repo.join("snapshots").join("abc123").join("Q4_K_M.gguf");
        std::fs::create_dir_all(snapshot.parent().unwrap()).unwrap();
        std::fs::write(&snapshot, b"gguf-bytes").unwrap();

        let repos = scan_cache(dir.path());
        assert_eq!(repos.len(), 1);
        let found = &repos[0];
        assert_eq!(found.repo_id, "org/name");
        assert_eq!(found.revision.as_deref(), Some("abc123"));
        assert!(found.via_ref);
        assert!(!found.loose);
        assert_eq!(found.ggufs().len(), 1);
        assert_eq!(found.ggufs()[0].name, "Q4_K_M.gguf");
        assert_eq!(found.ggufs()[0].size, 10);
        assert!(found.find("q4_k_m").is_some());
    }

    #[test]
    fn a_snapshot_without_a_ref_still_lists_its_files() {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().join("models--org--name");
        let snapshot = repo.join("snapshots").join("deadbeef");
        std::fs::create_dir_all(&snapshot).unwrap();
        std::fs::write(snapshot.join("model.safetensors"), b"x").unwrap();
        let repos = scan_cache(dir.path());
        assert_eq!(repos[0].revision.as_deref(), Some("deadbeef"));
        assert!(!repos[0].via_ref);
        assert_eq!(repos[0].weights().len(), 1);
    }

    #[test]
    fn a_plain_folder_of_weights_is_offered_as_loose() {
        let dir = tempfile::tempdir().unwrap();
        let folder = dir.path().join("my-models");
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(folder.join("qwen3-8b.gguf"), b"gguf").unwrap();
        std::fs::write(folder.join("README.md"), b"docs").unwrap();
        let repos = scan_cache(dir.path());
        assert_eq!(repos.len(), 1);
        assert!(repos[0].loose);
        assert_eq!(repos[0].repo_id, "my-models");
        assert_eq!(repos[0].files.len(), 1, "README is not a weight");
    }

    #[test]
    fn shards_sort_behind_whole_files_and_are_recognised() {
        assert!(is_shard_name("model-00001-of-00004.safetensors"));
        assert!(!is_shard_name("model.safetensors"));
        assert!(!is_shard_name("qwen3-8b.gguf"));
        let repo = CachedRepo {
            repo_id: "o/n".into(),
            repo_dir: PathBuf::from("/tmp"),
            revision: None,
            via_ref: false,
            files: vec![
                CachedFile {
                    name: "model-00001-of-00002.safetensors".into(),
                    path: PathBuf::from("a"),
                    size: 1,
                },
                CachedFile { name: "model.safetensors".into(), path: PathBuf::from("b"), size: 2 },
            ],
            loose: false,
        };
        let weights = repo.weights();
        assert_eq!(weights[0].name, "model.safetensors");
    }

    #[test]
    fn an_empty_or_missing_cache_directory_scans_to_nothing() {
        assert!(scan_cache(Path::new("C:\\surely\\not\\a\\cache")).is_empty());
        let dir = tempfile::tempdir().unwrap();
        assert!(scan_cache(dir.path()).is_empty());
    }

    // -- download, against a local server ---------------------------------

    /// What the file server was asked.
    #[derive(Default)]
    struct Seen {
        requests: AtomicUsize,
        ranges: Mutex<Vec<Option<String>>>,
    }

    /// A one-file HTTP server on `127.0.0.1:0`, with range support.
    struct FileServer {
        base: String,
        seen: Arc<Seen>,
        handle: tokio::task::JoinHandle<()>,
    }

    impl Drop for FileServer {
        fn drop(&mut self) {
            self.handle.abort();
        }
    }

    impl FileServer {
        async fn start(body: Vec<u8>) -> FileServer {
            let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
            let port = listener.local_addr().unwrap().port();
            let seen = Arc::new(Seen::default());
            let body = Arc::new(body);
            let task_seen = seen.clone();
            let handle = tokio::spawn(async move {
                loop {
                    let Ok((stream, _)) = listener.accept().await else { return };
                    let body = body.clone();
                    let seen = task_seen.clone();
                    tokio::spawn(async move {
                        let _ = answer(stream, body, seen).await;
                    });
                }
            });
            FileServer { base: format!("http://127.0.0.1:{port}"), seen, handle }
        }

        fn url(&self, file: &str) -> String {
            format!("{}/{}", self.base, file)
        }

        fn requests(&self) -> usize {
            self.seen.requests.load(Ordering::SeqCst)
        }

        fn ranges(&self) -> Vec<Option<String>> {
            self.seen.ranges.lock().unwrap_or_else(|e| e.into_inner()).clone()
        }
    }

    async fn answer(
        mut stream: tokio::net::TcpStream,
        body: Arc<Vec<u8>>,
        seen: Arc<Seen>,
    ) -> std::io::Result<()> {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut buffer = Vec::new();
        let mut chunk = [0u8; 4096];
        let head_end = loop {
            let read = stream.read(&mut chunk).await?;
            if read == 0 {
                return Ok(());
            }
            buffer.extend_from_slice(&chunk[..read]);
            if let Some(position) = buffer.windows(4).position(|window| window == b"\r\n\r\n") {
                break position;
            }
        };
        let head = String::from_utf8_lossy(&buffer[..head_end]);
        let mut range = None;
        for line in head.lines().skip(1) {
            if let Some((name, value)) = line.split_once(':') {
                if name.eq_ignore_ascii_case("range") {
                    range = Some(value.trim().to_string());
                }
            }
        }
        seen.requests.fetch_add(1, Ordering::SeqCst);
        seen.ranges.lock().unwrap_or_else(|e| e.into_inner()).push(range.clone());
        let start = range
            .as_deref()
            .and_then(|value| value.strip_prefix("bytes="))
            .and_then(|value| value.strip_suffix('-'))
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(0);
        if start == 0 {
            let head =
                format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
            stream.write_all(head.as_bytes()).await?;
            stream.write_all(&body).await?;
        } else if start < body.len() {
            let payload = &body[start..];
            let head = format!(
                "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {}-{}/{}\r\nConnection: close\r\n\r\n",
                payload.len(),
                start,
                body.len() - 1,
                body.len()
            );
            stream.write_all(head.as_bytes()).await?;
            stream.write_all(payload).await?;
        } else {
            stream
                .write_all(
                    b"HTTP/1.1 416 Range Not Satisfiable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                )
                .await?;
        }
        stream.shutdown().await?;
        Ok(())
    }

    fn digest_of(bytes: &[u8]) -> String {
        let mut hasher = Sha256::new();
        hasher.update(bytes);
        hex(&hasher.finalize())
    }

    #[tokio::test]
    async fn a_complete_matching_file_is_skipped_without_a_request() {
        let dir = tempfile::tempdir().unwrap();
        let destination = dir.path().join("model.gguf");
        std::fs::write(&destination, b"already-complete").unwrap();
        let expected = sha256_file(&destination).unwrap();
        let server = FileServer::start(b"different bytes".to_vec()).await;
        let client = reqwest::Client::new();

        let report =
            download(&client, &server.url("model.gguf"), &destination, None, Some(&expected), |_, _| {})
                .await
                .unwrap();

        assert_eq!(server.requests(), 0, "a verified file is not fetched again");
        assert_eq!(report.path, destination);
        assert_eq!(report.bytes, 16);
        assert_eq!(report.sha256.as_deref(), Some(expected.as_str()));
        assert_eq!(report.resumed_from, 16, "the report says everything was already here");
        assert_eq!(std::fs::read(&destination).unwrap(), b"already-complete");
        assert!(!dir.path().join("model.gguf.part").exists());
    }

    #[tokio::test]
    async fn a_fresh_download_lands_under_the_final_name() {
        let dir = tempfile::tempdir().unwrap();
        let destination = dir.path().join("Q4_K_M.gguf");
        let partial = dir.path().join("Q4_K_M.gguf.part");
        let body = b"GGUF model bytes, not really".to_vec();
        let expected = digest_of(&body);
        let server = FileServer::start(body.clone()).await;
        let client = reqwest::Client::new();

        let report =
            download(&client, &server.url("Q4_K_M.gguf"), &destination, None, Some(&expected), |_, _| {})
                .await
                .unwrap();

        assert_eq!(server.requests(), 1);
        assert_eq!(server.ranges(), vec![None], "a fresh download asks for no range");
        assert_eq!(report.path, destination);
        assert_eq!(report.bytes, body.len() as u64);
        assert_eq!(report.sha256.as_deref(), Some(expected.as_str()));
        assert_eq!(report.resumed_from, 0);
        assert_eq!(std::fs::read(&destination).unwrap(), body);
        assert!(!partial.exists(), "the partial is renamed, not left behind");
    }

    #[tokio::test]
    async fn a_digest_mismatch_fails_and_discards_the_partial() {
        let dir = tempfile::tempdir().unwrap();
        let destination = dir.path().join("model.gguf");
        let partial = dir.path().join("model.gguf.part");
        let body = b"the bytes the server really sent".to_vec();
        let expected = "0".repeat(64);
        let server = FileServer::start(body.clone()).await;
        let client = reqwest::Client::new();

        let error =
            download(&client, &server.url("model.gguf"), &destination, None, Some(&expected), |_, _| {})
                .await
                .unwrap_err();

        match error {
            DownloadError::Checksum { expected: named, actual } => {
                assert_eq!(named, expected);
                assert_eq!(actual, digest_of(&body));
            }
            other => panic!("expected a checksum error, got {other:?}"),
        }
        assert!(!destination.exists(), "corrupt bytes are never renamed into place");
        assert!(!partial.exists(), "the failed partial is removed");
    }

    #[tokio::test]
    async fn a_partial_from_an_earlier_run_resumes_at_its_offset() {
        let dir = tempfile::tempdir().unwrap();
        let destination = dir.path().join("model.gguf");
        let partial = dir.path().join("model.gguf.part");
        let body = b"0123456789abcdef".to_vec();
        let split = 7;
        std::fs::write(&partial, &body[..split]).unwrap();
        let expected = digest_of(&body);
        let server = FileServer::start(body.clone()).await;
        let client = reqwest::Client::new();

        let report =
            download(&client, &server.url("model.gguf"), &destination, None, Some(&expected), |_, _| {})
                .await
                .unwrap();

        assert_eq!(server.ranges(), vec![Some(format!("bytes={split}-"))]);
        assert_eq!(report.resumed_from, split as u64);
        assert_eq!(report.bytes, body.len() as u64);
        assert_eq!(report.sha256.as_deref(), Some(expected.as_str()));
        assert_eq!(std::fs::read(&destination).unwrap(), body);
        assert!(!partial.exists(), "the resumed partial becomes the final file");
    }

    #[tokio::test]
    async fn a_complete_partial_that_hashes_is_adopted_without_a_download() {
        // A crash between the last flush and the rename leaves the whole
        // file in `.part`; asking for `bytes=<length>-` gets a 416 forever.
        let dir = tempfile::tempdir().unwrap();
        let destination = dir.path().join("model.gguf");
        let partial = dir.path().join("model.gguf.part");
        let body = b"the whole file, already on disk".to_vec();
        std::fs::write(&partial, &body).unwrap();
        let expected = digest_of(&body);
        let server = FileServer::start(body.clone()).await;
        let client = reqwest::Client::new();

        let report =
            download(&client, &server.url("model.gguf"), &destination, None, Some(&expected), |_, _| {})
                .await
                .expect("a 416 on a complete, matching partial is not a failure");

        assert_eq!(server.requests(), 1, "the 416 request is the only one");
        assert_eq!(server.ranges(), vec![Some(format!("bytes={}-", body.len()))]);
        assert_eq!(report.bytes, body.len() as u64);
        assert_eq!(report.resumed_from, body.len() as u64, "everything was already here");
        assert_eq!(report.sha256.as_deref(), Some(expected.as_str()));
        assert_eq!(std::fs::read(&destination).unwrap(), body, "the partial is renamed into place");
        assert!(!partial.exists());
    }

    #[tokio::test]
    async fn a_complete_partial_that_does_not_hash_is_fetched_again_once() {
        let dir = tempfile::tempdir().unwrap();
        let destination = dir.path().join("model.gguf");
        let partial = dir.path().join("model.gguf.part");
        let body = b"the bytes the server really serves".to_vec();
        // Same length, different bytes: the resume asks for one byte too
        // many and the server answers 416, as the real Hub does.
        std::fs::write(&partial, vec![b'X'; body.len()]).unwrap();
        let expected = digest_of(&body);
        let server = FileServer::start(body.clone()).await;
        let client = reqwest::Client::new();

        let report =
            download(&client, &server.url("model.gguf"), &destination, None, Some(&expected), |_, _| {})
                .await
                .expect("the download starts over instead of failing on 416");

        assert_eq!(server.requests(), 2, "one 416, then one fresh request");
        assert_eq!(
            server.ranges(),
            vec![Some(format!("bytes={}-", body.len())), None],
            "the retry asks for the file from 0"
        );
        assert_eq!(report.resumed_from, 0);
        assert_eq!(std::fs::read(&destination).unwrap(), body);
        assert!(!partial.exists());
    }

    #[tokio::test]
    async fn a_partial_is_not_resumed_without_a_digest_to_check_it() {
        // No digest means no way to tell a stale prefix from a good one, so
        // `download` discards it and starts from 0.
        let dir = tempfile::tempdir().unwrap();
        let destination = dir.path().join("model.gguf");
        let partial = dir.path().join("model.gguf.part");
        let body = b"the file this url serves".to_vec();
        std::fs::write(&partial, b"a different file's prefix").unwrap();
        let server = FileServer::start(body.clone()).await;
        let client = reqwest::Client::new();

        let report =
            download(&client, &server.url("model.gguf"), &destination, None, None, |_, _| {}).await.unwrap();

        assert_eq!(server.requests(), 1);
        assert_eq!(server.ranges(), vec![None], "without a digest nothing is resumed");
        assert_eq!(report.resumed_from, 0);
        assert_eq!(report.sha256.as_deref(), Some(digest_of(&body).as_str()));
        assert_eq!(std::fs::read(&destination).unwrap(), body);
        assert!(!partial.exists());
    }

    #[tokio::test]
    async fn a_stale_partial_that_does_not_hash_never_becomes_the_file() {
        let dir = tempfile::tempdir().unwrap();
        let destination = dir.path().join("model.gguf");
        let partial = dir.path().join("model.gguf.part");
        let body = b"the real weights".to_vec();
        let split = 8;
        // Same length as the prefix the server will skip, but not its bytes:
        // the resumed file is only accepted if the whole digest verifies.
        std::fs::write(&partial, vec![b'X'; split]).unwrap();
        let expected = digest_of(&body);
        let server = FileServer::start(body).await;
        let client = reqwest::Client::new();

        let error =
            download(&client, &server.url("model.gguf"), &destination, None, Some(&expected), |_, _| {})
                .await
                .unwrap_err();

        assert!(matches!(error, DownloadError::Checksum { .. }), "got {error:?}");
        assert_eq!(server.ranges(), vec![Some(format!("bytes={split}-"))]);
        assert!(!destination.exists(), "the stale prefix must not be adopted");
        assert!(!partial.exists(), "the stale partial is removed on mismatch");
    }

    // -- the listing and the search, against a local server ----------------

    /// A one-answer JSON server: it answers `status` and `body` to whatever is
    /// asked, and records the request targets so a test can hold the route to
    /// what the Hub documents.
    struct JsonServer {
        base: String,
        asked: Arc<Mutex<Vec<String>>>,
        handle: tokio::task::JoinHandle<()>,
    }

    impl Drop for JsonServer {
        fn drop(&mut self) {
            self.handle.abort();
        }
    }

    impl JsonServer {
        async fn start(status: u16, body: &str) -> JsonServer {
            let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
            let port = listener.local_addr().unwrap().port();
            let asked = Arc::new(Mutex::new(Vec::new()));
            let recorded = asked.clone();
            let answer = format!(
                "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\
                 Connection: close\r\n\r\n{body}",
                body.len()
            )
            .into_bytes();
            let handle = tokio::spawn(async move {
                loop {
                    let Ok((mut stream, _)) = listener.accept().await else { return };
                    let asked = recorded.clone();
                    let answer = answer.clone();
                    tokio::spawn(async move {
                        use tokio::io::{AsyncReadExt, AsyncWriteExt};
                        let mut buffer = Vec::new();
                        let mut chunk = [0u8; 2048];
                        while let Ok(read) = stream.read(&mut chunk).await {
                            if read == 0 {
                                return;
                            }
                            buffer.extend_from_slice(&chunk[..read]);
                            if buffer.windows(4).any(|window| window == b"\r\n\r\n") {
                                break;
                            }
                        }
                        let head = String::from_utf8_lossy(&buffer).into_owned();
                        let target = head
                            .lines()
                            .next()
                            .and_then(|line| line.split_whitespace().nth(1))
                            .unwrap_or_default()
                            .to_string();
                        asked.lock().unwrap_or_else(|e| e.into_inner()).push(target);
                        let _ = stream.write_all(&answer).await;
                        let _ = stream.shutdown().await;
                    });
                }
            });
            JsonServer { base: format!("http://127.0.0.1:{port}"), asked, handle }
        }

        fn asked(&self, index: usize) -> String {
            self.asked.lock().unwrap_or_else(|e| e.into_inner()).get(index).cloned().unwrap_or_default()
        }
    }

    /// The Hub's answer, in its own shape: siblings with LFS digests, the commit
    /// `sha`, and a file with no LFS entry at all.
    const LISTING: &str = r#"{
        "sha": "0f1e2d3c",
        "siblings": [
            {"rfilename": "Q4_K_M.gguf", "size": 42, "lfs": {"oid": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "size": 42}},
            {"rfilename": "config.json"},
            {"rfilename": "README.md", "lfs": {"oid": "not-a-digest"}}
        ]
    }"#;

    #[tokio::test]
    async fn a_listing_names_every_file_with_its_size_and_digest() {
        let server = JsonServer::start(200, LISTING).await;
        let reference = parse_ref("org/name@main").unwrap().at(&server.base);
        let listing = list_repo_files(&reqwest::Client::new(), &reference, None).await.unwrap();

        assert_eq!(server.asked(0), "/api/models/org/name/revision/main?blobs=true");
        assert_eq!(listing.pinned, "0f1e2d3c", "the commit the snapshot folder is named after");
        assert_eq!(listing.files.len(), 3);
        let gguf = &listing.files[0];
        assert_eq!(gguf.name, "Q4_K_M.gguf", "the listing is in name order, as a picker shows it");
        assert_eq!(gguf.size, Some(42));
        assert!(gguf.is_weights());
        assert_eq!(
            gguf.sha256.as_deref(),
            Some("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
        );
        // A file with no LFS entry has no size or digest, and is not a failure.
        let config = &listing.files[2];
        assert_eq!(config.name, "config.json");
        assert_eq!(config.size, None);
        assert_eq!(config.sha256, None);
        // A short or malformed `oid` is not a digest either.
        assert_eq!(listing.files[1].name, "README.md");
        assert_eq!(listing.files[1].sha256, None);
    }

    #[tokio::test]
    async fn a_listing_that_is_not_one_says_which_url() {
        let server = JsonServer::start(200, r#"{"siblings": "nope"}"#).await;
        let reference = parse_ref("org/name").unwrap().at(&server.base);
        let error = list_repo_files(&reqwest::Client::new(), &reference, None).await.unwrap_err();
        let DownloadError::Http(message) = error else { panic!("expected an HTTP error") };
        assert!(message.contains("no `siblings` list"), "{message}");
        assert!(message.contains("/api/models/org/name?blobs=true"), "{message}");
    }

    #[tokio::test]
    async fn a_missing_repository_names_the_url_and_the_id() {
        let server = JsonServer::start(404, "{}").await;
        let reference = parse_ref("org/nothing").unwrap().at(&server.base);
        let error = list_repo_files(&reqwest::Client::new(), &reference, None).await.unwrap_err();
        let DownloadError::Http(message) = error else { panic!("expected an HTTP error") };
        assert!(message.contains("does not exist"), "{message}");
        assert!(message.contains("repository id"), "{message}");
    }

    #[tokio::test]
    async fn a_search_answers_the_hubs_rows() {
        let body = r#"[
            {"id": "bartowski/Qwen3-8B-GGUF", "downloads": 1200, "likes": 8, "pipeline_tag": "text-generation"},
            {"id": "org/other", "downloads": 3}
        ]"#;
        let server = JsonServer::start(200, body).await;
        let hits = search_repos(&reqwest::Client::new(), &server.base, "qwen3 8b", 5, None).await.unwrap();
        assert_eq!(server.asked(0), "/api/models?search=qwen3+8b&limit=5");
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].id, "bartowski/Qwen3-8B-GGUF");
        assert_eq!(hits[0].downloads, 1200);
        assert_eq!(hits[0].pipeline, "text-generation");
        assert_eq!(hits[1].likes, 0, "a row that says nothing says zero");
        // An empty query is refused before a request is made.
        let error = search_repos(&reqwest::Client::new(), &server.base, "   ", 5, None).await.unwrap_err();
        assert!(matches!(error, DownloadError::Http(_)));
        assert_eq!(server.asked(1), "");
    }
}
