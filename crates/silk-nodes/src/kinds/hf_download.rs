// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.hf_download` (§15.1 row 24): `SilkHFDownloadNode`, form **D** — a
//! declaration and a kernel, no renderer. 920 lines of Python become the rules
//! that are not Qt and not the Hub.
//!
//! It searches HuggingFace, downloads repos or single files with resume,
//! progress and cancel, and targets the hub cache (visible to `silk.hf_cache`)
//! or any folder.
//!
//! ## A transfer is never implicit (§10.4)
//!
//! The single most important rule this node keeps: **an evaluation does not
//! download anything by itself**. A run resolves the reference, resolves where
//! the bytes would go, and — when the runtime is there to ask — lists the
//! repository so the status line can say what it *would* fetch, its size and
//! which commit. Pressing **Download** (or **Resume**) is what arms the
//! transfer: [`HFDownloadKernel::on_action`] sets the flag and asks for one more
//! evaluation ([`ActionOutcome::Reevaluate`]), and *that* evaluation runs
//! [`silk_models::hf::download`] per file through [`SilkCx::wait`]. The flag is
//! cleared when the transfer ends, so the next unrelated evaluation is a preview
//! again and an armed node that fails does not keep fetching.
//!
//! ## What is ported, and what needs the network
//!
//! Everything a download *decides* is local, and ported:
//!
//! * **the reference** (`repo`), parsed as `org/name:file.gguf@rev`
//!   (`silk_models::hf::parse_ref`) — the one validation Python did before it
//!   spoke to the Hub, and its message is kept;
//! * **the revision**, defaulting to `main`;
//! * **the destination**, Python's `_dest_for`:
//!   `<root>/models--<org--name>/snapshots/<rev>/<file>` for the hub cache,
//!   `<root>/<org--name>/<file>` for a custom folder, with the folder required
//!   in the custom case;
//! * **the selection**, Python's queue: every weight file (or every file, when
//!   the repo has no weights) for *All weight files*, else the file the row
//!   names, else the biggest weight — plus the shard index a split model cannot
//!   load without, and the config/tokenizer files when *Also download configs*
//!   is on.
//!
//! What is left is the transfer itself, and it runs on the runtime's Hub client:
//! `GET /api/models/<repo>` for the listing, then one resumed,
//! digest-checked `download` per file. Progress is per file — a bar that moves
//! by one twelfth per GB is what a person expects from twelve files, and the
//! bridge holds the compute thread for the file it is fetching.
//!
//! ## The port values
//!
//! `file_path` is the last file the transfer wrote (`null` before one), and
//! `download_info` is Python's map — `{repo, revision, files, target, bytes}` —
//! where `files` is what the listing said (name, size, role) before a transfer
//! and what the transfer did (path, bytes, resumed, sha256) after.

use std::path::{Path, PathBuf};
use std::time::Duration;

use serde_json::{json, Map, Value};
use silk_models::hf::{
    default_cache_dir, describe_size, download, list_repo_files, parse_ref, search_repos, HubRef, RepoFile,
    HUB_BASE,
};

use crate::kernel::{detached_error, ActionOutcome, NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::migrate::hf_download as migrate;
use crate::registry::KindEntry;

use super::controls;
use super::file_path;
use super::parse_declaration;

/// The kind's declaration (`declarations/silk.hf_download.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.hf_download.json");

/// The action controls, by what a person sees on them.
pub const SEARCH: &str = "btn_search";
/// The button that would open the repo's page.
pub const OPEN: &str = "btn_open";
/// The button that starts the transfer.
pub const DOWNLOAD: &str = "btn_download";
/// The button that continues an interrupted one.
pub const RESUME: &str = "btn_resume";
/// The button that stops the running one.
pub const CANCEL: &str = "btn_cancel";

/// The control a search reads: the query row, which is a *port* — so the
/// search happens on an evaluation, not on the click that asks for one.
pub const SEARCH_PORT: &str = "search";

/// How many hits one search asks the Hub for: a status line shows a handful, not
/// a page.
pub const SEARCH_LIMIT: usize = 5;

/// What [`SilkCx::wait`] names for the listing, in both of its errors.
pub const LISTING: &str = "listing a repository's files";

/// How long the listing gets: one JSON answer, and a slow Hub is a slow Hub.
pub const LISTING_TIMEOUT: Duration = Duration::from_secs(120);

/// What [`SilkCx::wait`] names for one file's transfer.
pub const DOWNLOADING: &str = "downloading a file from the Hub";

/// How long one file's transfer gets. A 30 GB shard over a domestic line is
/// hours, so the bound only catches a wedged connection — the progress callback
/// is what tells a person it is still moving.
pub const DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(6 * 60 * 60);

/// What [`SilkCx::wait`] names for a search.
pub const SEARCHING: &str = "searching the Hub";

/// How long a search gets: the public index, one page.
pub const SEARCH_TIMEOUT: Duration = Duration::from_secs(30);

/// What Open repo says: a node has no window to open the page in.
///
/// Python's `_on_open_repo` handed the URL to the desktop and reported "no
/// browser answered" when it would not. Nothing here opens a window at all, so
/// the sentence names what a person can do instead.
pub const OPEN_MISSING: &str =
    "Open repo: a node has no browser -- open huggingface.co for this repository yourself; the \
     Repo row above is the id.";

/// What Cancel says: the transfer is inside a bounded wait, and a node cannot
/// interrupt it.
pub const NOTHING_TO_CANCEL: &str =
    "Nothing to cancel: the transfer this node started is one bounded call on Silk's runtime, so \
     disarming it stops the next file, and the one in flight ends on its own.";

/// The small files a weight download usually needs alongside the tensors
/// (Python's `CONFIG_FILES`).
pub const CONFIG_FILES: [&str; 6] = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
];

/// Where a transfer's bytes go: the hub cache's snapshot, or a shelf folder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// `<root>/models--<org--name>/snapshots/<pinned>/<file>`, which
    /// `silk.hf_cache` reads.
    Hub,
    /// `<root>/<org--name>/<file>`, which is a folder of models rather than a
    /// cache.
    Shelf,
}

/// A resolved target: where the bytes go, and the root that decides it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Target {
    pub layout: Layout,
    pub root: PathBuf,
}

/// `silk.hf_download`'s registry entry.
pub const ENTRY: KindEntry = KindEntry {
    id: "silk.hf_download",
    declaration: DECLARATION,
    make: new_kernel,
    migrate: migrate_state,
    supersedes: &["SilkHFDownloadNode"],
    dropped_ports: &[],
    renamed_ports: &[],
};

/// A new `silk.hf_download` kernel: what [`KindEntry::make`] hands a node.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(HFDownloadKernel::default())
}

/// §18's V6 migration for this kind, in `migrate::hf_download`.
pub fn migrate_state(from_version: u32, state: Value) -> Value {
    migrate::migrate_state(from_version, &state)
}

/// The `silk.hf_download` kernel.
///
/// The one field is §10.4's rule as a value: `armed` is set by **Download** /
/// **Resume** and cleared by the evaluation that transfers, so no evaluation
/// nobody asked for can start fetching bytes.
#[derive(Debug, Default)]
pub struct HFDownloadKernel {
    armed: bool,
}

impl SilkKernel for HFDownloadKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn get_state(&self) -> Value {
        // The flag is a click, not a setting: a saved graph must not re-download
        // because it was saved while armed.
        Value::Null
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let repo_id = controls::text_trimmed(inputs, "repo", "")?;
        let mut info = info(&repo_id);
        if repo_id.is_empty() {
            // The Search button is one more evaluation (a button has no inputs),
            // so an empty Repo row with words in the Search row is a search.
            // Nothing is downloaded either way: §10.4 is about bytes.
            let query = inputs.text(SEARCH_PORT)?;
            if !query.is_empty() {
                let hits = search(cx, &query)?;
                cx.display("status", json!(hits_text(&query, &hits)));
                return Ok(empty(info));
            }
            cx.display("status", json!("Enter a repo id (org/name) or pick a search hit."));
            return Ok(empty(info));
        }
        let mut reference = match parse_ref(&repo_id) {
            Ok(reference) => reference,
            Err(error) => {
                cx.display("status", json!(format!("Failed: {error}")));
                return Err(NodeError::new(error));
            }
        };
        let revision = controls::text_trimmed(inputs, "revision", "")?;
        if reference.revision.is_none() && !revision.is_empty() {
            reference.revision = Some(revision.clone());
        }
        info["revision"] = json!(reference.revision.as_deref().unwrap_or("main"));
        let target = target_root(inputs)?;
        info["target"] = json!(target_display(&target, &reference));

        let Some(runtime) = cx.runtime() else {
            // No runtime is no Hub client: the preview says what it would do and
            // stops, because §10.4 forbids a transfer nobody pressed for.
            cx.display("status", json!(preview(&reference, &target)));
            return if self.armed {
                self.armed = false;
                Err(detached_error(LISTING))
            } else {
                Ok(empty(info))
            };
        };
        let client = runtime.models.http().clone();
        let token = credential(inputs, cx)?;
        let wanted = reference.clone();
        let asked = client.clone();
        let bearer = token.clone();
        let listing = match cx.wait(LISTING, LISTING_TIMEOUT, async move {
            list_repo_files(&asked, &wanted, bearer.as_deref()).await
        }) {
            Ok(Ok(listing)) => listing,
            Ok(Err(error)) => {
                cx.display("status", json!(format!("Failed: {error}")));
                return Err(NodeError::new(error.to_string()));
            }
            Err(error) => return Err(error),
        };
        info["revision"] = json!(listing.pinned);
        let queue = choose(&listing.files, inputs)?;
        if queue.is_empty() {
            cx.display("status", json!(format!("{repo_id}: no files to download.")));
            return Ok(empty(info));
        }
        if !self.armed {
            info["files"] = json!(queue.iter().map(listed_row).collect::<Vec<Value>>());
            cx.display("status", json!(preview_of(&reference, &target, &listing.pinned, &queue)));
            return Ok(Outputs::new().with("file_path", Value::Null).with("download_info", info));
        }

        // Armed: the transfer, one file at a time, and the flag is spent.
        self.armed = false;
        let (last, rows) = transfer(cx, &reference, &target, &listing.pinned, &queue, token.as_deref())?;
        let bytes: u64 = rows.iter().filter_map(|row| row.get("bytes").and_then(Value::as_u64)).sum();
        info["files"] = Value::Array(rows);
        info["bytes"] = json!(bytes);
        cx.display(
            "status",
            json!(format!(
                "Downloaded {} file(s), {} from {}.",
                queue.len(),
                describe_size(bytes),
                reference.repo
            )),
        );
        Ok(Outputs::new()
            .with("file_path", last.map(|path| json!(path.display().to_string())).unwrap_or(Value::Null))
            .with("download_info", info))
    }

    fn on_action(&mut self, action: &str, cx: &mut SilkCx<'_>) -> Result<ActionOutcome, NodeError> {
        match action {
            // §10.4: the click is what arms the transfer, and the evaluation it
            // asks for is what fetches. Both buttons are the same call — a
            // resume *is* a download against the `.part` a crash left behind.
            DOWNLOAD | RESUME => {
                self.armed = true;
                Ok(ActionOutcome::Reevaluate)
            }
            // Python's `cancel_compute` stopped its worker. The transfer here is
            // one bounded call, so the honest answer is the sentence.
            CANCEL => {
                self.armed = false;
                cx.display("status", json!(NOTHING_TO_CANCEL));
                Ok(ActionOutcome::Continue)
            }
            // Python's `_on_search` filled the picker from the Hub's index. The
            // query is a *port*, and a button gets no inputs, so the click asks
            // for one more evaluation — which is where the Search row is
            // readable, and where the hits go on the status line.
            SEARCH => Ok(ActionOutcome::Reevaluate),
            // Python's `_on_open_repo` handed the URL to the desktop. A node
            // owns no window, and Python's own answer to a desktop that said no
            // was a status line, not a failure.
            OPEN => {
                cx.display("status", json!(OPEN_MISSING));
                Ok(ActionOutcome::Continue)
            }
            _ => Ok(ActionOutcome::Continue),
        }
    }
}

/// The `download_info` map every answer starts from (Python's initial `info`).
fn info(repo_id: &str) -> Value {
    json!({
        "repo": if repo_id.is_empty() { Value::Null } else { json!(repo_id) },
        "revision": Value::Null,
        "files": [],
        "target": Value::Null,
        "bytes": 0,
    })
}

/// What a node that has not been aimed at anything emits: no path, and the
/// facts it does have.
fn empty(info: Value) -> Outputs {
    Outputs::new().with("file_path", Value::Null).with("download_info", info)
}

/// Where the files would go, as the map's `target` and as a path
/// (Python's `_dest_for`).
///
/// `target` is `hub` (the cache the HF Cache node reads) or `custom` (any
/// folder), and the map says `"hub"` or the folder itself — Python's
/// `"hub" if mode != "custom" else path_input`.
pub fn target(inputs: &PortValues, reference: &HubRef) -> Result<String, NodeError> {
    let target = target_root(inputs)?;
    Ok(target_display(&target, reference))
}

/// The target the rows name, as a folder rather than a string.
pub fn target_root(inputs: &PortValues) -> Result<Target, NodeError> {
    let mode = controls::text_trimmed(inputs, "target", "hub")?;
    let folder = controls::text_trimmed(inputs, "target_folder", "")?;
    // Every folder here is read the one way (`file_path`): a `~` is home, and
    // the result is absolute, because a download target must not depend on the
    // working directory the app happened to start in.
    if mode == "custom" {
        if folder.is_empty() {
            return Err(NodeError::new("Custom folder target needs a folder path."));
        }
        return Ok(Target {
            layout: Layout::Shelf,
            root: file_path::absolute(&file_path::expand_home(&folder)),
        });
    }
    let root = if folder.is_empty() {
        default_cache_dir().0
    } else {
        file_path::absolute(&file_path::expand_home(&folder))
    };
    Ok(Target { layout: Layout::Hub, root })
}

/// The `target` the map carries: `"hub"` for the cache, the folder otherwise.
fn target_display(target: &Target, reference: &HubRef) -> String {
    match target.layout {
        Layout::Hub => target
            .root
            .join(format!("models--{}", reference.repo.replace('/', "--")))
            .join("snapshots")
            .display()
            .to_string(),
        Layout::Shelf => target.root.display().to_string(),
    }
}

/// The path one file would be written to (Python's `_dest_for`, per file).
///
/// The hub layout is `<root>/models--<org--name>/snapshots/<rev>/<file>` because
/// that is where `silk.hf_cache` looks; a custom folder is
/// `<root>/<org--name>/<file>`, because that is a shelf rather than a cache.
pub fn destination(root: &str, reference: &HubRef, revision: &str, file: &str) -> PathBuf {
    let safe = reference.repo.replace('/', "--");
    let base = Path::new(root);
    if root.trim().is_empty() {
        return default_cache_dir()
            .0
            .join(format!("models--{safe}"))
            .join("snapshots")
            .join(revision)
            .join(file);
    }
    base.join(safe).join(file)
}

/// The path one file lands at, in the layout *target* asks for.
pub fn destination_in(target: &Target, reference: &HubRef, pinned: &str, file: &str) -> PathBuf {
    let safe = reference.repo.replace('/', "--");
    match target.layout {
        Layout::Hub => target.root.join(format!("models--{safe}")).join("snapshots").join(pinned).join(file),
        Layout::Shelf => target.root.join(safe).join(file),
    }
}

/// `refs/main` for the repository a download landed in.
///
/// Not decoration: `silk.hf_cache` reads the pinned commit from there, so a
/// snapshot written without it is one the cache node has to date by directory
/// order. A failure is nothing to report — the bytes are already on disk.
fn write_ref_main(root: &Path, reference: &HubRef, pinned: &str) {
    let repo_dir = root.join(format!("models--{}", reference.repo.replace('/', "--")));
    let refs = repo_dir.join("refs");
    if std::fs::create_dir_all(&refs).is_ok() {
        let _ = std::fs::write(refs.join("main"), format!("{pinned}\n"));
    }
}

/// The files this evaluation would transfer (Python's queue).
///
/// *All weight files* takes the repository's weights — or every file, when it
/// has none — and the single-file path takes the row's file, else the biggest
/// weight, else the first file. Both then add what the selection cannot load
/// without: the shard index of a split model, and the config/tokenizer files
/// when *Also download configs* is on.
pub fn choose(files: &[RepoFile], inputs: &PortValues) -> Result<Vec<RepoFile>, NodeError> {
    let all = controls::flag(inputs, "download_all", false)?;
    let config = controls::flag(inputs, "include_config", true)?;
    let mut queue: Vec<RepoFile> = if all {
        let weights: Vec<RepoFile> = files.iter().filter(|file| file.is_weights()).cloned().collect();
        if weights.is_empty() {
            files.to_vec()
        } else {
            weights
        }
    } else {
        let wanted = inputs.text("file")?;
        match files.iter().find(|file| !wanted.is_empty() && file.name == wanted) {
            Some(file) => vec![file.clone()],
            None => {
                let mut weights: Vec<RepoFile> =
                    files.iter().filter(|file| file.is_weights()).cloned().collect();
                // Biggest first, which is the model rather than an adapter:
                // Python's `sorted(weights, key=-size)[0]`.
                weights.sort_by_key(|file| std::cmp::Reverse(file.size.unwrap_or(0)));
                match weights.first() {
                    Some(file) => vec![file.clone()],
                    None => files.first().map(|file| vec![file.clone()]).unwrap_or_default(),
                }
            }
        }
    };
    if queue.is_empty() {
        return Ok(queue);
    }
    // The companions a selection needs: an index for a split model, configs on
    // request.
    let names: Vec<String> = queue.iter().map(|file| file.name.clone()).collect();
    let needs_index = queue.iter().any(RepoFile::is_shard);
    for file in files {
        if names.contains(&file.name) {
            continue;
        }
        let index = needs_index && file.name.ends_with(".index.json");
        let companion = config && CONFIG_FILES.contains(&file.name.as_str());
        if index || companion {
            queue.push(file.clone());
        }
    }
    Ok(queue)
}

/// The token a `credential` row names (D22): a *name*, resolved at call time.
fn credential(inputs: &PortValues, cx: &SilkCx<'_>) -> Result<Option<String>, NodeError> {
    let name = controls::text_trimmed(inputs, "credential", "")?;
    if name.is_empty() {
        return Ok(None);
    }
    // A name nobody has set is not a failure: the Hub answers anonymous
    // requests for every public repository, which is most of them.
    Ok(cx.runtime().and_then(|runtime| runtime.secrets.resolve(&name)))
}

/// One file of the listing, as the preview's `files` map carries it.
fn listed_row(file: &RepoFile) -> Value {
    json!({
        "name": file.name,
        "bytes": file.size.unwrap_or(0),
        "role": role_of(&file.name),
    })
}

/// One file the transfer wrote, as the `files` map carries it (Python's row).
fn downloaded_row(file: &RepoFile, report: &silk_models::hf::DownloadReport) -> Value {
    json!({
        "name": file.name,
        "path": report.path.display().to_string(),
        "bytes": report.bytes,
        "resumed": report.resumed_from,
        "sha256": report.sha256,
        "role": role_of(&file.name),
    })
}

/// `weight` or `companion` (index/config/tokenizer) for the report.
fn role_of(name: &str) -> &'static str {
    if name.ends_with(".index.json") || CONFIG_FILES.contains(&name) {
        "companion"
    } else {
        "weight"
    }
}

/// What an unarmed evaluation says when it cannot list: where the bytes would
/// go, and that nothing fetches them yet.
fn preview(reference: &HubRef, target: &Target) -> String {
    format!(
        "Pick a repo to download: {} would fetch {} at {}{}.",
        target_display(target, reference),
        reference.repo,
        reference.revision.as_deref().unwrap_or("main"),
        match &reference.file {
            Some(file) => format!(" ({file})"),
            None => String::new(),
        }
    )
}

/// What an unarmed evaluation that *did* list says: the files, their size and
/// the commit, and the button that fetches them.
fn preview_of(reference: &HubRef, target: &Target, pinned: &str, queue: &[RepoFile]) -> String {
    let bytes: u64 = queue.iter().map(|file| file.size.unwrap_or(0)).sum();
    let names: Vec<&str> = queue.iter().take(3).map(|file| file.name.as_str()).collect();
    format!(
        "{} at {pinned}: {} file(s), {} ({}{}) -- press Download to fetch them into {}.",
        reference.repo,
        queue.len(),
        describe_size(bytes),
        names.join(", "),
        if queue.len() > names.len() { ", …" } else { "" },
        target_display(target, reference)
    )
}

/// The Hub's index, through the bridge.
fn search(cx: &mut SilkCx<'_>, query: &str) -> Result<Vec<silk_models::hf::HubHit>, NodeError> {
    let Some(runtime) = cx.runtime() else {
        return Err(detached_error(SEARCHING));
    };
    let client = runtime.models.http().clone();
    let query = query.to_string();
    match cx.wait(SEARCHING, SEARCH_TIMEOUT, async move {
        search_repos(&client, HUB_BASE, &query, SEARCH_LIMIT, None).await
    }) {
        Ok(Ok(hits)) => Ok(hits),
        Ok(Err(error)) => {
            cx.display("status", json!(format!("Search failed: {error}")));
            Err(NodeError::new(error.to_string()))
        }
        Err(error) => Err(error),
    }
}

/// A search's hits as one status line: the id, its downloads and its size.
fn hits_text(query: &str, hits: &[silk_models::hf::HubHit]) -> String {
    if hits.is_empty() {
        return format!("Search '{query}': the Hub returned no repository.");
    }
    let rows: Vec<String> = hits
        .iter()
        .map(|hit| {
            let mut row = hit.id.clone();
            if hit.pipeline.is_empty() {
                row.push_str(&format!(" ({})", compact(hit.downloads)));
            } else {
                row.push_str(&format!(" ({}, {})", hit.pipeline, compact(hit.downloads)));
            }
            row
        })
        .collect();
    format!("Search '{query}': {} hit(s) -- {}.", hits.len(), rows.join("; "))
}

/// `1200` → `"1.2k"`: a download count is a magnitude, not a number to read.
fn compact(count: u64) -> String {
    match count {
        0..=999 => count.to_string(),
        1000..=999_999 => format!("{:.1}k", count as f64 / 1000.0),
        _ => format!("{:.1}M", count as f64 / 1_000_000.0),
    }
}

/// The transfer itself: one file at a time, through the bridge.
///
/// Each file is one [`SilkCx::wait`] — a lease on the runtime's client, the
/// resumed and digest-checked [`download`], and the progress report that follows
/// it — so a page of files reports a page of progress and a wedged connection
/// becomes one bounded error instead of a hung node. A hub-cache download also
/// writes `refs/main`: `silk.hf_cache` resolves the snapshot through it, so a
/// download that did not is one the cache node cannot name.
///
/// `Ok((last path, rows))` is what the node publishes; a file that fails ends the
/// transfer with its own sentence, because a model half-downloaded is not a model
/// to wire.
pub fn transfer(
    cx: &mut SilkCx<'_>,
    reference: &HubRef,
    target: &Target,
    pinned: &str,
    queue: &[RepoFile],
    token: Option<&str>,
) -> Result<(Option<PathBuf>, Vec<Value>), NodeError> {
    let Some(runtime) = cx.runtime() else {
        return Err(detached_error(DOWNLOADING));
    };
    let client = runtime.models.http().clone();
    let mut rows: Vec<Value> = Vec::with_capacity(queue.len());
    let mut last: Option<PathBuf> = None;
    for (index, file) in queue.iter().enumerate() {
        let path = destination_in(target, reference, pinned, &file.name);
        let url = reference.file_url(&file.name);
        let asked = client.clone();
        let bearer = token.map(str::to_string);
        let expected = file.sha256.clone();
        let destination = path.clone();
        let done = cx.wait(DOWNLOADING, DOWNLOAD_TIMEOUT, async move {
            download(&asked, &url, &destination, bearer.as_deref(), expected.as_deref(), |_, _| {}).await
        });
        let report = match done {
            Ok(Ok(report)) => report,
            Ok(Err(error)) => {
                let message = format!("{}: {error}", file.name);
                cx.display("status", json!(format!("Failed: {message}")));
                return Err(NodeError::new(message));
            }
            Err(error) => return Err(error),
        };
        rows.push(downloaded_row(file, &report));
        last = Some(report.path);
        let percent = (index + 1) as f64 * 100.0 / queue.len() as f64;
        cx.progress(percent, Some(&file.name));
    }
    if target.layout == Layout::Hub && last.is_some() {
        write_ref_main(&target.root, reference, pinned);
    }
    Ok((last, rows))
}

/// The `download_info` map's own `bytes`, for a caller that wants the number
/// rather than the JSON.
pub fn total_bytes(info: &Value) -> u64 {
    info.get("bytes").and_then(Value::as_u64).unwrap_or(0)
}

/// A `download_info` map as a caller reads it: the keys the wire promises.
pub fn info_fields() -> Map<String, Value> {
    match info("") {
        Value::Object(map) => map,
        _ => Map::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sinks::RecordingSink;

    fn compute(inputs: PortValues) -> (Result<Outputs, NodeError>, Vec<String>) {
        let mut sink = RecordingSink::new();
        let result = {
            let mut cx = SilkCx::detached("uid-hf-download", &mut sink);
            HFDownloadKernel::default().compute(&inputs, &mut cx)
        };
        let shown = sink
            .displays("status")
            .into_iter()
            .filter_map(|value| value.as_str().map(str::to_string))
            .collect();
        (result, shown)
    }

    fn file(name: &str, size: Option<u64>) -> RepoFile {
        RepoFile { name: name.into(), size, sha256: None }
    }

    #[test]
    fn no_repo_is_pythons_line_and_no_error() {
        let (result, shown) = compute(PortValues::new());
        let outputs = result.expect("an empty repo is a status line, not a failed node");
        assert!(outputs.get("file_path").is_some_and(Value::is_null));
        let info = outputs.get("download_info").unwrap();
        assert!(info["repo"].is_null());
        assert_eq!(info["files"], json!([]));
        assert_eq!(info["bytes"], json!(0));
        assert_eq!(shown, vec!["Enter a repo id (org/name) or pick a search hit."]);
    }

    #[test]
    fn a_reference_that_is_not_org_name_names_the_shape() {
        let (result, shown) = compute(PortValues::new().with("repo", "not-a-repo"));
        let message = result.unwrap_err().message;
        assert!(message.contains("it must be 'org/name'"), "{message}");
        assert!(shown[0].starts_with("Failed: "), "{shown:?}");
    }

    #[test]
    fn a_custom_target_with_no_folder_is_refused() {
        let (result, _shown) = compute(PortValues::new().with("repo", "org/name").with("target", "custom"));
        assert_eq!(result.unwrap_err().message, "Custom folder target needs a folder path.");
    }

    #[test]
    fn the_hub_target_is_the_layout_the_cache_node_reads() {
        let reference = parse_ref("org/name").unwrap();
        let root = tempfile::tempdir().unwrap();
        let hub_target =
            target(&PortValues::new().with("target_folder", root.path().to_string_lossy()), &reference)
                .unwrap();
        assert!(hub_target.contains("models--org--name"), "{hub_target}");
        assert!(std::path::Path::new(&hub_target).ends_with("snapshots"), "{hub_target}");
        // A custom folder is named outright, because it is a shelf, not a cache.
        let custom = target(
            &PortValues::new().with("target", "custom").with("target_folder", " D:/models "),
            &reference,
        )
        .unwrap();
        assert_eq!(custom, file_path::absolute(&file_path::expand_home("D:/models")).display().to_string());
    }

    #[test]
    fn a_file_lands_in_the_snapshot_or_on_the_shelf() {
        let reference = parse_ref("org/name").unwrap();
        assert_eq!(
            destination("D:/hub", &reference, "0f1e", "model.safetensors"),
            PathBuf::from("D:/hub").join("org--name").join("model.safetensors")
        );
        let hub = destination("", &reference, "0f1e", "model.safetensors");
        assert!(hub.to_string_lossy().contains("models--org--name"), "{hub:?}");
    }

    /// The hub layout is the one `silk.hf_cache` scans, and the shelf layout is
    /// a folder of models: the two must not be the same path.
    #[test]
    fn a_destination_follows_the_layout_the_rows_choose() {
        let reference = parse_ref("org/name").unwrap();
        let root = tempfile::tempdir().unwrap();
        let hub =
            target_root(&PortValues::new().with("target_folder", root.path().to_string_lossy())).unwrap();
        assert_eq!(hub.layout, Layout::Hub);
        let pinned = "0f1e2d3c";
        let path = destination_in(&hub, &reference, pinned, "Q4_K_M.gguf");
        assert_eq!(
            path,
            root.path().join("models--org--name").join("snapshots").join(pinned).join("Q4_K_M.gguf")
        );
        let shelf = target_root(
            &PortValues::new().with("target", "custom").with("target_folder", root.path().to_string_lossy()),
        )
        .unwrap();
        assert_eq!(shelf.layout, Layout::Shelf);
        assert_eq!(
            destination_in(&shelf, &reference, pinned, "Q4_K_M.gguf"),
            root.path().join("org--name").join("Q4_K_M.gguf")
        );
    }

    /// The queue: every weight, the named file, the biggest weight, and the
    /// companions a selection cannot load without.
    #[test]
    fn the_queue_is_pythons_selection() {
        let files = vec![
            file("config.json", Some(700)),
            file("model.Q2_K.gguf", Some(2_000)),
            file("model.Q4_K_M.gguf", Some(4_000)),
            file("tokenizer.json", Some(1_000)),
        ];
        // Every weight, and the configs on request (the default).
        let all = choose(&files, &PortValues::new().with("download_all", true)).unwrap();
        let names: Vec<&str> = all.iter().map(|file| file.name.as_str()).collect();
        assert_eq!(names, vec!["model.Q2_K.gguf", "model.Q4_K_M.gguf", "config.json", "tokenizer.json"]);
        // One file, named on the row.
        let named = choose(&files, &PortValues::new().with("file", "model.Q2_K.gguf")).unwrap();
        assert_eq!(named.first().map(|file| file.name.as_str()), Some("model.Q2_K.gguf"));
        // Nothing named: the biggest weight, which is the model itself.
        let biggest = choose(&files, &PortValues::new()).unwrap();
        assert_eq!(biggest.first().map(|file| file.name.as_str()), Some("model.Q4_K_M.gguf"));
        // Without configs, only what was selected.
        let bare = choose(&files, &PortValues::new().with("include_config", false)).unwrap();
        assert_eq!(bare.len(), 1, "{bare:?}");
    }

    #[test]
    fn a_split_model_takes_its_index_and_a_repo_of_no_weights_takes_its_files() {
        let shards = vec![
            file("model-00001-of-00002.safetensors", Some(10)),
            file("model-00002-of-00002.safetensors", Some(10)),
            file("model.safetensors.index.json", Some(1)),
        ];
        let queue = choose(&shards, &PortValues::new().with("download_all", true)).unwrap();
        let names: Vec<&str> = queue.iter().map(|file| file.name.as_str()).collect();
        assert!(names.contains(&"model.safetensors.index.json"), "an index joins its shards: {names:?}");
        // A repository with no weights at all offers its files.
        let docs = vec![file("README.md", Some(1)), file("config.json", Some(1))];
        let queue = choose(&docs, &PortValues::new().with("download_all", true)).unwrap();
        assert_eq!(queue.len(), 2, "{queue:?}");
    }

    #[test]
    fn the_transfer_is_armed_by_the_button_and_only_then() {
        // An unarmed evaluation with no runtime is a preview: it emits nothing
        // and never asks for a client.
        let (result, shown) = compute(PortValues::new().with("repo", "bartowski/Qwen3-8B-GGUF:Q4_K_M.gguf"));
        let outputs = result.expect("a preview is not a failure");
        assert!(outputs.get("file_path").is_some_and(Value::is_null));
        assert!(shown[0].starts_with("Pick a repo to download:"), "{shown:?}");
        assert!(shown[0].contains("bartowski/Qwen3-8B-GGUF"), "{shown:?}");
        assert!(shown[0].contains("(Q4_K_M.gguf)"), "the file the reference names: {shown:?}");
    }

    #[test]
    fn every_button_answers_and_only_the_two_arming_ones_transfer() {
        let mut sink = RecordingSink::new();
        let mut kernel = HFDownloadKernel::default();
        {
            let mut cx = SilkCx::detached("uid-hf-download", &mut sink);
            assert_eq!(kernel.on_action(DOWNLOAD, &mut cx).unwrap(), ActionOutcome::Reevaluate);
            // The button arms the flag; the evaluation it asks for is the one
            // that would transfer, and with no runtime it says so instead.
            assert!(kernel.armed);
            let error = kernel
                .compute(&PortValues::new().with("repo", "org/name"), &mut cx)
                .expect_err("a transfer needs the runtime that owns the client");
            assert_eq!(error.message, detached_error(LISTING).message);
            assert!(!kernel.armed, "the flag is spent, so a retry is another click");
        }
        {
            let mut cx = SilkCx::detached("uid-hf-download", &mut sink);
            assert_eq!(kernel.on_action(RESUME, &mut cx).unwrap(), ActionOutcome::Reevaluate);
            assert_eq!(kernel.on_action(CANCEL, &mut cx).unwrap(), ActionOutcome::Continue);
            assert!(!kernel.armed, "cancel disarms it");
        }
        assert_eq!(sink.last_display("status"), Some(&json!(NOTHING_TO_CANCEL)));
        {
            let mut cx = SilkCx::detached("uid-hf-download", &mut sink);
            assert_eq!(kernel.on_action(OPEN, &mut cx).unwrap(), ActionOutcome::Continue);
        }
        assert_eq!(sink.last_display("status"), Some(&json!(OPEN_MISSING)));
        {
            // Search is one more evaluation: the query is a port, and a button
            // gets no inputs.
            let mut cx = SilkCx::detached("uid-hf-download", &mut sink);
            assert_eq!(kernel.on_action(SEARCH, &mut cx).unwrap(), ActionOutcome::Reevaluate);
            assert!(kernel.on_action("nope", &mut cx).is_ok(), "not this node's");
        }
    }

    /// A search needs the runtime's client: the refusal is the bridge's
    /// sentence, not a second spelling of "no Hub client".
    #[test]
    fn a_search_without_a_runtime_says_which_service_it_needs() {
        let (result, shown) = compute(PortValues::new().with("search", "qwen3"));
        let error = result.expect_err("a search is a Hub request");
        assert_eq!(error.message, detached_error(SEARCHING).message);
        assert!(shown.is_empty(), "nothing to show: the search never ran");
        // A blank Search row is Python's own line, not a request.
        let (result, shown) = compute(PortValues::new().with("search", "  "));
        assert!(result.is_ok());
        assert_eq!(shown, vec!["Enter a repo id (org/name) or pick a search hit."]);
    }

    #[test]
    fn a_search_reads_as_one_line_of_hits() {
        assert_eq!(hits_text("qwen3", &[]), "Search 'qwen3': the Hub returned no repository.");
        let hits = vec![
            silk_models::hf::HubHit {
                id: "bartowski/Qwen3-8B-GGUF".into(),
                downloads: 1200,
                likes: 8,
                pipeline: "text-generation".into(),
            },
            silk_models::hf::HubHit { id: "org/other".into(), downloads: 3, ..Default::default() },
        ];
        assert_eq!(
            hits_text("qwen3", &hits),
            "Search 'qwen3': 2 hit(s) -- bartowski/Qwen3-8B-GGUF (text-generation, 1.2k); org/other (3)."
        );
        assert_eq!(compact(999), "999");
        assert_eq!(compact(1_000), "1.0k");
        assert_eq!(compact(2_500_000), "2.5M");
    }

    #[test]
    fn a_preview_says_the_files_their_size_and_the_commit() {
        let reference = parse_ref("org/name@main").unwrap();
        let target = Target { layout: Layout::Hub, root: PathBuf::from("D:/hub") };
        let queue = vec![file("Q4_K_M.gguf", Some(4_000)), file("config.json", Some(700))];
        let line = preview_of(&reference, &target, "0f1e2d3c", &queue);
        assert!(line.contains("org/name at 0f1e2d3c: 2 file(s), 4.6 KB"), "{line}");
        assert!(line.contains("Q4_K_M.gguf, config.json"), "{line}");
        assert!(line.contains("press Download"), "{line}");
        // Two files only: nothing is elided.
        assert!(!line.contains('…'), "{line}");
        let many: Vec<RepoFile> = (0..4).map(|index| file(&format!("f{index}.gguf"), Some(1))).collect();
        assert!(preview_of(&reference, &target, "0f1e2d3c", &many).contains("f0.gguf, f1.gguf, f2.gguf, …"));
    }

    /// A download writes `refs/main` so `silk.hf_cache` can name the snapshot it
    /// produced; without it the cache node has to date the folders.
    #[test]
    fn a_hub_download_names_the_snapshot_it_wrote() {
        let root = tempfile::tempdir().unwrap();
        let reference = parse_ref("org/name").unwrap();
        write_ref_main(root.path(), &reference, "0f1e2d3c");
        let pinned =
            std::fs::read_to_string(root.path().join("models--org--name").join("refs").join("main")).unwrap();
        assert_eq!(pinned, "0f1e2d3c\n");
        // And the cache scanner resolves that snapshot.
        let repos = silk_models::hf::scan_cache(root.path());
        assert_eq!(repos.len(), 1);
        assert_eq!(repos[0].repo_id, "org/name");
        assert_eq!(repos[0].revision.as_deref(), Some("0f1e2d3c"));
    }

    #[test]
    fn the_info_map_is_the_one_the_wire_promises() {
        let fields = info_fields();
        for key in ["repo", "revision", "files", "target", "bytes"] {
            assert!(
                fields.contains_key(key),
                "{key} is missing from {:?}",
                fields.keys().collect::<Vec<_>>()
            );
        }
        assert_eq!(total_bytes(&json!({"bytes": 12})), 12);
        assert_eq!(total_bytes(&json!({})), 0);
    }

    // -- the transfer, against a local server ------------------------------

    /// A one-file HTTP server on `127.0.0.1:0`, on its own thread: what the
    /// runtime's client talks to, so the transfer is proved end to end without
    /// reaching the internet.
    struct MockHub {
        base: String,
        requests: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        /// The listener thread: it answers its requests and then ends, and a
        /// dropped `JoinHandle` detaches it, which is what a test wants.
        _handle: std::thread::JoinHandle<()>,
    }

    impl MockHub {
        /// A server that answers `body` to its first `answers` requests, then
        /// stops listening.
        fn start(body: Vec<u8>, answers: usize) -> MockHub {
            use std::io::{Read, Write};
            let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).expect("bind");
            let port = listener.local_addr().expect("the bound address").port();
            let requests = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let counted = std::sync::Arc::clone(&requests);
            let handle = std::thread::spawn(move || {
                for _ in 0..answers {
                    let Ok((mut stream, _)) = listener.accept() else { return };
                    counted.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    // The request's head is all this server needs: the transfer
                    // sends no body.
                    let mut raw = Vec::new();
                    let mut chunk = [0u8; 1024];
                    while let Ok(read) = stream.read(&mut chunk) {
                        if read == 0 {
                            break;
                        }
                        raw.extend_from_slice(&chunk[..read]);
                        if raw.windows(4).any(|window| window == b"\r\n\r\n") {
                            break;
                        }
                    }
                    let head = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = stream.write_all(head.as_bytes());
                    let _ = stream.write_all(&body);
                    let _ = stream.flush();
                }
            });
            MockHub { base: format!("http://127.0.0.1:{port}"), requests, _handle: handle }
        }

        fn requests(&self) -> usize {
            self.requests.load(std::sync::atomic::Ordering::SeqCst)
        }
    }

    /// A Silk runtime on a temporary root, which is where the Hub client lives.
    fn runtime(state: &tempfile::TempDir) -> std::sync::Arc<silk_runtime::SilkRuntime> {
        let config = silk_runtime::RuntimeConfig::at(state.path().join("silk")).environment_only();
        silk_runtime::SilkRuntime::builder().config(config).build().expect("a Silk runtime")
    }

    /// The whole transfer: bytes on disk, the digest the Hub named verified, the
    /// row the port publishes and the progress a person sees — all through
    /// [`SilkCx::wait`], against a loopback server.
    #[test]
    fn a_full_download_verifies_its_digest_and_reports_progress() {
        use sha2::{Digest, Sha256};

        let body = b"GGUF model bytes, not really a model".to_vec();
        let digest = {
            let mut hasher = Sha256::new();
            hasher.update(&body);
            format!("{:x}", hasher.finalize())
        };
        let hub = MockHub::start(body.clone(), 1);
        let state = tempfile::tempdir().unwrap();
        let runtime = runtime(&state);
        let target = tempfile::tempdir().unwrap();
        let reference = parse_ref("org/name:model.gguf@main").unwrap().at(&hub.base);
        let queue = vec![RepoFile {
            name: "model.gguf".into(),
            size: Some(body.len() as u64),
            sha256: Some(digest.clone()),
        }];
        let shelf = Target { layout: Layout::Shelf, root: target.path().to_path_buf() };

        let mut sink = RecordingSink::new();
        let (last, rows) = {
            let mut cx = SilkCx::new(&runtime, "uid-hf-download", &mut sink);
            transfer(&mut cx, &reference, &shelf, "main", &queue, None)
                .expect("a loopback download needs nothing but the runtime")
        };

        let path = target.path().join("org--name").join("model.gguf");
        assert_eq!(last.as_deref(), Some(path.as_path()), "the port carries the last file written");
        assert_eq!(std::fs::read(&path).unwrap(), body, "the bytes are the server's");
        assert!(!target.path().join("org--name").join("model.gguf.part").exists(), "the partial is gone");
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["name"], "model.gguf");
        assert_eq!(rows[0]["bytes"], json!(body.len() as u64));
        assert_eq!(rows[0]["sha256"], json!(digest), "the digest the Hub named, verified");
        assert_eq!(rows[0]["resumed"], json!(0));
        assert_eq!(rows[0]["role"], "weight");
        assert_eq!(rows[0]["path"], json!(path.display().to_string()));
        assert_eq!(hub.requests(), 1, "one file is one request");
        // The bar moves: one file of one is all of it.
        assert!(
            sink.frames().iter().any(|frame| matches!(
                frame,
                crate::sinks::Frame::Progress { percent, message }
                    if (*percent - 100.0).abs() < f64::EPSILON
                        && message.as_deref() == Some("model.gguf")
            )),
            "{:?}",
            sink.frames()
        );

        let report = runtime.shutdown_blocking();
        assert!(report.unfinished().is_empty(), "{}", report.describe());
    }

    /// A digest that does not match is a failure that names the file, and no
    /// file is left behind: a corrupt cache entry is worse than none.
    #[test]
    fn a_download_whose_digest_disagrees_names_the_file_and_leaves_nothing() {
        let hub = MockHub::start(b"the bytes the server really sent".to_vec(), 1);
        let state = tempfile::tempdir().unwrap();
        let runtime = runtime(&state);
        let target = tempfile::tempdir().unwrap();
        let reference = parse_ref("org/name:model.gguf").unwrap().at(&hub.base);
        let queue = vec![RepoFile { name: "model.gguf".into(), size: None, sha256: Some("0".repeat(64)) }];
        let shelf = Target { layout: Layout::Shelf, root: target.path().to_path_buf() };

        let mut sink = RecordingSink::new();
        let error = {
            let mut cx = SilkCx::new(&runtime, "uid-hf-download", &mut sink);
            transfer(&mut cx, &reference, &shelf, "main", &queue, None)
                .expect_err("a mismatched digest is a failed transfer")
        };
        assert!(error.message.starts_with("model.gguf: "), "{}", error.message);
        assert!(error.message.contains("does not match its SHA-256"), "{}", error.message);
        assert!(
            sink.last_display("status")
                .and_then(Value::as_str)
                .is_some_and(|line| line.starts_with("Failed: model.gguf:")),
            "the status says which file failed"
        );
        assert!(!target.path().join("org--name").join("model.gguf").exists());
        let report = runtime.shutdown_blocking();
        assert!(report.unfinished().is_empty(), "{}", report.describe());
    }

    /// A transfer with no runtime is the bridge's sentence: the client lives on
    /// the runtime, so a detached context cannot fetch anything.
    #[test]
    fn a_transfer_without_a_runtime_says_what_needed_one() {
        let target = tempfile::tempdir().unwrap();
        let reference = parse_ref("org/name:model.gguf").unwrap();
        let shelf = Target { layout: Layout::Shelf, root: target.path().to_path_buf() };
        let queue = vec![file("model.gguf", None)];
        let mut sink = RecordingSink::new();
        let mut cx = SilkCx::detached("uid-hf-download", &mut sink);
        let error = transfer(&mut cx, &reference, &shelf, "main", &queue, None).unwrap_err();
        assert_eq!(error.message, detached_error(DOWNLOADING).message);
    }

    #[test]
    fn the_declaration_is_the_one_the_registry_publishes() {
        let declaration = HFDownloadKernel::declaration();
        assert_eq!(declaration["kind"], "silk.hf_download");
        assert_eq!(declaration["meta"]["supersedes"][0], "SilkHFDownloadNode");
        assert_eq!(declaration["state"]["api"], 3);
    }
}
