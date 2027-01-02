// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The six Tier-1 web tools (§9.2's Web row, Appendix C, R7), in-process on
//! `gossamer-web 0.14` — no `gossamer-mcp` sidecar and no `gossamer.exe`.
//!
//! Python reached the public web through the `gossamer-web` wheel
//! (`functions/tools/web_tools.py`); the same package's pure-Rust core is
//! published on crates.io, so the same six tools run here as library calls:
//! `web_search`, `research_by_category`, `check_sources`, `inspect_html_page`,
//! `extract_document`, `web_download`. Names, arguments and failure envelopes
//! follow gossamer's own MCP schemas, and each is [`Floor::External`] — a call
//! sends the query or the URL off the machine, so the approval *is* the grant
//! (Appendix C).
//!
//! Three things this module has to get right, and where they live:
//!
//! * **Nothing blocking on an async worker.** gossamer 0.14 builds runtimes of
//!   its own (`fetch::shared_runtime`, plus a fresh current-thread runtime per
//!   `discovery::fetch_text` / `downloader::download_bytes` call) and blocks on
//!   them. Entering one from a Tokio worker panics — "Cannot start a runtime
//!   from within a runtime", and "Cannot drop a runtime in a context where
//!   blocking is not allowed" when that current-thread runtime is dropped. So
//!   every gossamer call here runs inside [`tokio::task::spawn_blocking`]
//!   through [`off_thread`], which also turns a joined panic into a tool error
//!   instead of an abort.
//! * **SSRF, at every entry.** [`guard`] is the single gate: a URL reaches a
//!   gossamer fetch only after `gossamer::ssrf::check_url`, which refuses
//!   loopback (`127.0.0.0/8`, `::1`), link-local (`169.254.0.0/16`, the cloud
//!   metadata address included), the RFC1918/ULA private ranges, `.local` and
//!   `.internal` names, and every scheme but `http`/`https`. gossamer also reads
//!   its own `GOSSAMER_ALLOW_PRIVATE`; Silk passes `allow_private` from its own
//!   switch ([`allow_private`]) instead, so an exported gossamer variable can
//!   never widen what an agent may reach.
//! * **The sandbox owns the disk, not gossamer.** Every path written or read
//!   here is resolved through [`Sandbox::resolve`] before the first byte moves:
//!   `web_download`'s destination, `inspect_html_page`'s `store_dir`,
//!   `extract_document`'s `store_dir` and its local-file source. A refused path
//!   is refused *before* any network request, which `tests/web.rs` pins by
//!   pairing an escaping path with a URL the SSRF guard would also reject and
//!   asserting the sandbox's message is the one returned.
//!
//! Cache hygiene: gossamer 0.14 creates `.gossamer_cache/` only when a
//! `CacheStore`/`RuntimeState` is built, and nothing here builds one — these
//! tools never drop a cache directory into a working tree. (Python pointed
//! `GOSSAMER_CACHE_DIR` at `~/.weave/silk/gossamer_cache` for the same reason.)
//!
//! What gossamer 0.14's Rust core does *not* carry, and these tools therefore
//! refuse with an actionable message rather than pretending: the provider
//! adapters behind most research categories (they ship in its Python toolbox,
//! `service::research::provider_factory_path` names them), its keyed search
//! engines, and its browser renderer. DuckDuckGo search, OpenAlex works,
//! liveness probes, HTML inspection, document extraction, the resource
//! downloader and the SSRF guard are all in-process here.

use std::io::Write;
use std::path::Path;
use std::sync::{Arc, LazyLock};
use std::time::Duration;

use gossamer::compat::{char_count, char_head, char_slice};
use serde_json::{json, Value as J};
use silk_core::{Floor, FnTool, Tool};
use silk_sandbox::{Access, PathLocks, Resolved, Sandbox};

use crate::util::{self, boolean, integer, object, string, strings, Args};

/// Characters of a reply handed back to the model (Python's `OUTPUT_LIMIT`).
const OUTPUT_LIMIT: usize = 20_000;

/// One HTML page, as bytes.
const PAGE_MAX_BYTES: usize = 4 * 1024 * 1024;

/// One document, before extraction: PDFs and decks are the large ones.
const DOCUMENT_MAX_BYTES: usize = 32 * 1024 * 1024;

/// One download. gossamer's `max_response_bytes` is larger; the tool caps here
/// so a call cannot fill a disk that the sandbox admitted.
const DOWNLOAD_MAX_BYTES: usize = 32 * 1024 * 1024;

const FETCH_TIMEOUT_SECONDS: f64 = 20.0;
const PROBE_TIMEOUT_SECONDS: f64 = 10.0;

/// A fetch inside one call: longer than gossamer's own 20s budget, so the
/// engine's timeout is the one that fires and its message is the one returned.
const FLIGHT_TIMEOUT: Duration = Duration::from_secs(120);

/// A document extraction or a download: parsing and streaming take longer.
const LONG_FLIGHT: Duration = Duration::from_secs(300);

/// gossamer's `check_sources` cap.
const MAX_URLS: usize = 20;

/// gossamer's `web_search`/`research_by_category` cap.
const MAX_RESULTS: i64 = 10;

/// gossamer's `providers` cap for a scholarly merge.
const MAX_MERGE_PROVIDERS: usize = 4;

/// Characters of one page's markdown when `search_only=false`.
const PAGE_MARKDOWN_CHARS: usize = 8_000;

/// Characters of a `query`-focused page selection.
const SECTION_MAX_CHARS: i64 = 8_000;

/// Links a reply carries.
const MAX_LINKS: i64 = 50;

/// Search providers gossamer's kernels know by name.
const SEARCH_PROVIDERS: [&str; 5] = ["duckduckgo", "google", "bing", "exa", "browser"];

/// Both path separators: a Windows path reaches these URL-shaped helpers too.
const SEPARATORS: [char; 2] = ['/', '\\'];

/// A bare DOI (`10.1234/x`, or `doi:10.1234/x`): resolved through `doi.org`,
/// which the SSRF guard then checks like any other host.
static BARE_DOI: LazyLock<regex::Regex> = LazyLock::new(|| {
    let pattern = r"^(?:doi:\s*)?10\.\d{4,9}/\S+$";
    regex::Regex::new(pattern).unwrap_or_else(|e| panic!("invalid bare-DOI regex {pattern:?}: {e}"))
});

// ── the guards ───────────────────────────────────────────────────────────

/// Whether private addresses may be fetched.
///
/// Off unless *Silk's* switch says otherwise. gossamer reads its own
/// `GOSSAMER_ALLOW_PRIVATE` inside `document::prepare_url`; honouring that here
/// would let one exported variable widen every agent's reach, silently.
fn allow_private() -> bool {
    std::env::var("SILK_WEB_ALLOW_PRIVATE").ok().filter(|value| !value.is_empty()).is_some_and(|value| {
        matches!(value.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on")
    })
}

/// The one SSRF gate: the URL unchanged, or the refusal the model reads.
fn guard(url: &str) -> Result<String, String> {
    let text = url.trim();
    if text.is_empty() {
        return Err("a URL is required: pass an absolute http(s) URL.".into());
    }
    gossamer::ssrf::check_url(text, allow_private(), None).map(|()| text.to_string()).map_err(|error| {
        format!(
            "blocked URL '{text}': {} — the SSRF guard refuses loopback, link-local \
                 (169.254.0.0/16, cloud metadata), private ranges and any scheme but http/https.",
            error.message()
        )
    })
}

/// Run one blocking gossamer call off the async worker threads.
///
/// `spawn_blocking` is what keeps gossamer's own `block_on` off a Tokio worker;
/// a panic inside the closure comes back as an `Err`, never as an abort.
async fn off_thread<T, F>(what: &str, f: F) -> Result<T, String>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, String> + Send + 'static,
{
    match tokio::task::spawn_blocking(f).await {
        Ok(result) => result,
        Err(error) => Err(format!("{what} stopped unexpectedly: {error}")),
    }
}

// ── argument readers ─────────────────────────────────────────────────────

fn arg_text(a: &Args, key: &str) -> String {
    util::s(a, key, "").trim().to_string()
}

fn arg_opt(a: &Args, key: &str) -> Option<String> {
    a.get(key).and_then(J::as_str).map(str::trim).filter(|v| !v.is_empty()).map(str::to_string)
}

/// An `enum` argument, refused with the values it may take.
fn arg_choice(a: &Args, key: &str, default: &str, allowed: &[&str]) -> Result<String, String> {
    let value = arg_opt(a, key).unwrap_or_else(|| default.to_string());
    let lowered = value.to_ascii_lowercase();
    if allowed.contains(&lowered.as_str()) {
        return Ok(lowered);
    }
    Err(format!(
        "`{key}` must be one of {}; got '{value}'.",
        allowed.iter().map(|v| format!("'{v}'")).collect::<Vec<_>>().join(", ")
    ))
}

// ── paths, every one through the sandbox ─────────────────────────────────

/// Resolve a directory for writing, creating it (and its parents) through the
/// sandbox as `create_directory` does: each level checked as it is made, then
/// the handle verified.
fn checked_dir(sb: &Sandbox, raw: &str) -> Result<Resolved, String> {
    let r = sb.resolve(raw, Access::Write)?;
    if r.path.is_dir() {
        sb.verify_dir(&r)?;
        return Ok(r);
    }
    let marker = Resolved { path: r.path.join(".silk-web"), mode: r.mode, rel: r.rel.clone() };
    sb.ensure_parent(&marker)?;
    if r.path.is_dir() {
        sb.verify_dir(&r)?;
        Ok(r)
    } else {
        Err(format!("'{}' exists but is not a directory.", r.rel))
    }
}

/// Write *bytes* to a sandbox-checked file, creating or replacing it.
///
/// Not `Sandbox::write_atomic`: that holds the file tools' `max_write_bytes`
/// (256 KiB by default) and a document is larger by nature. `open_write`
/// verifies that the handle it opened is the path that was checked, which is
/// the property that matters here.
fn checked_write(sb: &Sandbox, raw: &str, bytes: &[u8]) -> Result<Resolved, String> {
    let r = sb.resolve(raw, Access::Write)?;
    let mut file = sb.open_write(&r)?;
    file.write_all(bytes).map_err(|e| format!("cannot write '{}': {e}", r.rel))?;
    file.sync_all().map_err(|e| format!("cannot write '{}': {e}", r.rel))?;
    Ok(r)
}

/// A bare name is a filename (Python joined it onto `downloads/`); anything
/// else is a sandbox-relative path. Both are resolved, so `..` and absolute
/// paths outside the root are refused by [`Sandbox`].
fn checked_target(sb: &Sandbox, raw: &str) -> Result<Resolved, String> {
    let text = raw.trim();
    if text.is_empty() {
        return Err("`output_path` is required: a file path inside the sandbox (a bare name \
                    lands in downloads/)."
            .into());
    }
    let bare = !text.contains(['/', '\\']) && text != "." && text != "..";
    let target = if bare { format!("downloads/{text}") } else { text.to_string() };
    let r = sb.resolve(&target, Access::Write)?;
    if r.path.is_dir() {
        return Err(format!("'{}' is a directory; a download needs a file path.", r.rel));
    }
    sb.check_extension(&r.path)?;
    Ok(r)
}

/// The extension of a URL or path, lowercased and without the dot.
fn extension_of(source: &str) -> String {
    let no_fragment = source.split(['?', '#']).next().unwrap_or(source);
    let name = no_fragment.rsplit(SEPARATORS).next().unwrap_or(no_fragment);
    match name.rsplit_once('.') {
        Some((stem, ext)) if !stem.is_empty() => ext.to_ascii_lowercase(),
        _ => String::new(),
    }
}

/// A bare, safe file name for a stored document, *with* its extension.
///
/// gossamer's `document::sanitize_filename` returns `Path::stem` (it strips the
/// extension), which is right where gossamer uses it and wrong for a path we
/// write: a stored PDF must not lose its `.pdf`.
fn stored_name(source: &str) -> String {
    let no_fragment = source.split(['?', '#']).next().unwrap_or(source);
    let name = no_fragment.rsplit(SEPARATORS).next().unwrap_or(no_fragment).trim();
    let cleaned: String = name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') { c } else { '_' })
        .collect();
    let cleaned = cleaned.trim_start_matches('.').to_string();
    if cleaned.is_empty() {
        "document".into()
    } else {
        cleaned
    }
}

/// A stored name without its extension.
fn stem_of(name: &str) -> String {
    match name.rsplit_once('.') {
        Some((stem, _)) if !stem.is_empty() => stem.to_string(),
        _ => name.to_string(),
    }
}

/// `application/x-www-form-urlencoded`, unreserved set only: gossamer's own
/// `urlparts::quote_plus` is a private module in 0.14, so the one place Silk
/// needs it (an OpenAlex query string, a DOI) spells it here.
fn urlencode(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for byte in text.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => out.push(byte as char),
            b' ' => out.push_str("%20"),
            other => out.push_str(&format!("%{other:02X}")),
        }
    }
    out
}

fn is_http(source: &str) -> bool {
    let lowered = source.trim().to_ascii_lowercase();
    lowered.starts_with("http://") || lowered.starts_with("https://")
}

// ── reply shaping ────────────────────────────────────────────────────────

/// A reply the model reads: JSON, bounded, with a marker when it was cut.
fn reply(value: J) -> Result<String, String> {
    let text = value.to_string();
    if char_count(&text) <= OUTPUT_LIMIT {
        return Ok(text);
    }
    Ok(format!("{}\n… (truncated at {OUTPUT_LIMIT} chars)", char_head(&text, OUTPUT_LIMIT)))
}

// ── web_search ───────────────────────────────────────────────────────────

/// gossamer's provider-name refusal, as the model reads it.
fn unknown_provider(requested: &str) -> String {
    let headline = gossamer::search::unknown_provider_error(requested, &SEARCH_PROVIDERS)
        .and_then(|payload| payload.get("error").and_then(J::as_str).map(str::to_string))
        .unwrap_or_else(|| format!("Unknown search provider: '{requested}'"));
    format!("{headline}; providers: {}.", SEARCH_PROVIDERS.join(", "))
}

/// Why a provider named in the schema cannot be called in-process.
fn provider_unavailable(provider: &str) -> String {
    let key_note = if matches!(provider, "google" | "bing" | "exa") { ", which need API keys" } else { "" };
    format!(
        "provider '{provider}' has no in-process transport in gossamer-web 0.14: its search \
         adapters{key_note} ship with gossamer's Python toolbox, not its Rust core. Pass provider \
         'duckduckgo', or use research_by_category for domain routing."
    )
}

/// One DuckDuckGo HTML search, on gossamer's own URL builder and parser.
fn duckduckgo(query: &str, max_results: usize) -> Result<Vec<J>, String> {
    let url = gossamer::search::duckduckgo_search_url(query);
    let url = guard(&url)?;
    let (html, _final_url) = gossamer::discovery::fetch_text(&url, FETCH_TIMEOUT_SECONDS)
        .map_err(|error| format!("the search engine did not answer: {error}"))?;
    Ok(gossamer::search::duckduckgo_results(&html, max_results))
}

/// Fetch the top hits, each through the guard, bounded per page.
fn fetch_hits(hits: &mut [J], depth: usize, per_page: usize) {
    for hit in hits.iter_mut().take(depth) {
        let Some(url) = hit.get("url").and_then(J::as_str).map(str::to_string) else { continue };
        let outcome = match guard(&url) {
            Err(error) => Err(error),
            Ok(url) => gossamer::fetch::fetch_and_extract_single(&url, PAGE_MAX_BYTES)
                .map(|(markdown, _links)| markdown)
                .map_err(|error| error.message().to_string()),
        };
        match outcome {
            Ok(markdown) => {
                hit["markdown"] = json!(char_head(&markdown, per_page));
                hit["error"] = J::Null;
            }
            Err(error) => {
                hit["markdown"] = J::Null;
                hit["error"] = json!(error);
            }
        }
    }
}

async fn web_search(a: &Args) -> Result<String, String> {
    let query = arg_text(a, "query");
    if query.is_empty() {
        return Err("web_search needs `query`: a short search phrase, e.g. \"rust async book \
                    chapter\"."
            .into());
    }
    let requested = arg_opt(a, "provider").unwrap_or_else(|| "duckduckgo".into());
    let provider = gossamer::search::resolve_provider_name(&requested)
        .ok_or_else(|| unknown_provider(&requested))?
        .to_string();
    if provider != "duckduckgo" {
        return Err(provider_unavailable(&provider));
    }
    let max_results = util::i(a, "max_results", 5).clamp(1, MAX_RESULTS) as usize;
    let search_only = util::b(a, "search_only", true);
    let depth = util::i(a, "depth", 3).clamp(1, 5) as usize;
    // `max_tokens` caps each fetched page's excerpt: a token is about four
    // characters, and the default is the whole `PAGE_MARKDOWN_CHARS` budget.
    let per_page = match util::i(a, "max_tokens", 0).clamp(0, 8000) {
        0 => PAGE_MARKDOWN_CHARS,
        tokens => (tokens as usize * 4).clamp(500, PAGE_MARKDOWN_CHARS),
    };
    let searched = query.clone();
    let mut hits = off_thread("web_search", move || duckduckgo(&searched, max_results)).await?;
    if !search_only {
        hits = off_thread("web_search", move || {
            let mut hits = hits;
            fetch_hits(&mut hits, depth, per_page);
            Ok(hits)
        })
        .await?;
    }
    let count = hits.len();
    reply(json!({
        "query": query,
        "provider": provider,
        "search_only": search_only,
        "results": hits,
        "count": count,
    }))
}

// ── research_by_category ─────────────────────────────────────────────────

/// gossamer's category table, as `research_categories()` prints it.
fn taxonomy() -> Vec<J> {
    serde_json::from_str(gossamer::taxonomy::CATEGORIES_JSON).unwrap_or_default()
}

fn category_row(category: &str) -> Option<J> {
    taxonomy().into_iter().find(|row| row.get("category").and_then(J::as_str) == Some(category))
}

fn category_names() -> Vec<String> {
    taxonomy().iter().filter_map(|row| row.get("category").and_then(J::as_str).map(str::to_string)).collect()
}

fn category_providers(row: &J) -> Vec<String> {
    row.get("providers")
        .and_then(J::as_array)
        .map(|items| items.iter().filter_map(J::as_str).map(str::to_string).collect())
        .unwrap_or_default()
}

/// One OpenAlex `works` search: keyless, so it runs in-process.
fn openalex(a: &Args, query: &str, max_results: i64) -> Result<J, String> {
    let mut url =
        format!("https://api.openalex.org/works?search={}&per-page={max_results}", urlencode(query));
    // `title`/`author` become OpenAlex's verified filters; a caller-supplied
    // `filter` is appended verbatim (it is the provider's own expression).
    let mut filters: Vec<String> = Vec::new();
    if let Some(filter) = arg_opt(a, "filter") {
        filters.push(filter);
    }
    if let Some(title) = arg_opt(a, "title") {
        filters.push(format!("title.search:{}", urlencode(&title)));
    }
    if let Some(author) = arg_opt(a, "author") {
        filters.push(format!("raw_author_name.search:{}", urlencode(&author)));
    }
    if !filters.is_empty() {
        url.push_str("&filter=");
        url.push_str(&filters.join(","));
    }
    if let Some(select) = arg_opt(a, "select") {
        url.push_str("&select=");
        url.push_str(&urlencode(&select));
    }
    let url = guard(&url)?;
    let (body, _final_url) = gossamer::discovery::fetch_text(&url, FETCH_TIMEOUT_SECONDS)
        .map_err(|error| format!("OpenAlex did not answer: {error}"))?;
    let payload: J = serde_json::from_str(&body)
        .map_err(|error| format!("OpenAlex returned something that is not JSON: {error}"))?;
    let records: Vec<J> = payload
        .get("results")
        .and_then(J::as_array)
        .map(|items| items.iter().map(openalex_record).collect())
        .unwrap_or_default();
    let merged = gossamer::service::research::normalize_records(&J::Array(records), max_results);
    Ok(json!({
        "provider": "openalex",
        "total_available": payload
            .get("meta")
            .and_then(|meta| meta.get("count"))
            .cloned()
            .unwrap_or(J::Null),
        "count": merged.len(),
        "results": merged,
    }))
}

/// One OpenAlex work, flattened to gossamer's record shape.
fn openalex_record(work: &J) -> J {
    let authors: Vec<String> = work
        .get("authorships")
        .and_then(J::as_array)
        .map(|rows| {
            rows.iter()
                .filter_map(|row| row.get("author").and_then(|author| author.get("display_name")))
                .filter_map(J::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();
    let doi = work.get("doi").and_then(J::as_str).unwrap_or_default();
    let landing = work
        .get("primary_location")
        .and_then(|location| location.get("landing_page_url"))
        .and_then(J::as_str)
        .unwrap_or(doi);
    json!({
        "title": work.get("display_name").cloned().unwrap_or(J::Null),
        "url": landing,
        "doi": if doi.is_empty() { J::Null } else { json!(doi) },
        "year": work.get("publication_year").cloned().unwrap_or(J::Null),
        "authors": authors,
        "cited_by": work.get("cited_by_count").cloned().unwrap_or(J::Null),
        "open_access": work
            .get("open_access")
            .and_then(|access| access.get("is_oa"))
            .cloned()
            .unwrap_or(J::Null),
        "source": "openalex",
    })
}

/// Why a (category, provider) pair has no in-process route in 0.14.
fn no_route_message(category: &str, provider: &str, merge: &[String]) -> String {
    let named =
        if merge.is_empty() { format!("provider '{provider}'") } else { format!("providers {merge:?}") };
    let key_note =
        if matches!(provider, "epo" | "kipris" | "patentsview" | "lens" | "alphavantage" | "semanticscholar")
        {
            " (that one is key-gated: `~/.gossamer/keys.json`, or the provider's own variable)"
        } else {
            ""
        };
    format!(
        "{named} has no in-process route in gossamer-web 0.14{key_note}: category '{category}' \
         routes through adapters that ship with gossamer's Python toolbox, not its Rust core. \
         Use 'openalex' for scholarly works, or web_search for the open web."
    )
}

async fn research_by_category(a: &Args) -> Result<String, String> {
    let query = arg_text(a, "query");
    let requested_category = arg_opt(a, "category").map(|value| value.to_ascii_lowercase());
    if query.is_empty() && requested_category.is_none() {
        // gossamer's documented discovery path: no query and no category means
        // the taxonomy itself comes back, so the caller can pick a provider.
        return reply(json!({
            "categories": taxonomy(),
            "hint": "Omit `category` to auto-route a query; pass `provider` to choose a source \
                     inside the category.",
        }));
    }
    if query.is_empty() {
        return Err("research_by_category needs `query`: keywords to research (omit both `query` \
                    and `category` for the taxonomy)."
            .into());
    }
    let category = match requested_category {
        Some(category) => {
            if category_row(&category).is_none() {
                return Err(format!(
                    "unknown category '{category}'; categories: {}.",
                    category_names().join(", ")
                ));
            }
            category
        }
        // gossamer's classifier -- the same keyword kernel its Python
        // `CATEGORIES` table is probed against.
        None => gossamer::categories::classify_query(Some(&query)),
    };
    let row = category_row(&category)
        .ok_or_else(|| format!("category '{category}' is missing from the taxonomy"))?;
    let providers = category_providers(&row);
    let provider = match arg_opt(a, "provider") {
        Some(provider) => {
            let lowered = provider.to_ascii_lowercase();
            if !providers.contains(&lowered) {
                return Err(format!(
                    "provider '{provider}' is not in category '{category}'; its providers are {}.",
                    providers.join(", ")
                ));
            }
            lowered
        }
        None => row.get("default_provider").and_then(J::as_str).unwrap_or("duckduckgo").to_string(),
    };
    let merge: Vec<String> =
        util::list(a, "providers").iter().map(|name| name.to_ascii_lowercase()).collect();
    if !merge.is_empty() {
        if arg_opt(a, "provider").is_some() {
            return Err("`providers` (a scholarly merge) and `provider` (one source) are mutually \
                        exclusive; pass one of them."
                .into());
        }
        if category != "scholarly" {
            return Err(format!(
                "`providers` is supported only for scholarly research; category '{category}' \
                 takes `provider` instead."
            ));
        }
        if merge.len() > MAX_MERGE_PROVIDERS {
            return Err(format!(
                "`providers` takes at most {MAX_MERGE_PROVIDERS} sources; got {}.",
                merge.len()
            ));
        }
        for name in &merge {
            if !providers.contains(name) {
                return Err(format!(
                    "provider '{name}' is not in category 'scholarly'; its providers are {}.",
                    providers.join(", ")
                ));
            }
        }
    }
    if merge.is_empty() {
        for knob in ["filter", "select", "title", "author"] {
            if arg_opt(a, knob).is_some() && provider != "openalex" {
                return Err(format!(
                    "`{knob}` is OpenAlex-native and valid only with provider 'openalex'; \
                     '{provider}' does not take it."
                ));
            }
        }
    }
    let max_results = util::i(a, "max_results", 5).clamp(1, MAX_RESULTS);
    if provider == "duckduckgo" {
        let searched = query.clone();
        let hits =
            off_thread("research_by_category", move || duckduckgo(&searched, max_results as usize)).await?;
        let count = hits.len();
        return reply(json!({
            "query": query,
            "category": category,
            "provider": "duckduckgo",
            "results": hits,
            "count": count,
        }));
    }
    if provider == "openalex" {
        let mut out = if merge.is_empty() {
            let args = a.clone();
            let searched = query.clone();
            off_thread("research_by_category", move || openalex(&args, &searched, max_results)).await?
        } else {
            // A merge of scholarly sources: openalex is the one with an
            // in-process transport, and the rest name themselves honestly.
            let args = a.clone();
            let searched = query.clone();
            let mut out =
                off_thread("research_by_category", move || openalex(&args, &searched, max_results)).await?;
            let skipped: Vec<String> =
                merge.iter().filter(|name| name.as_str() != "openalex").cloned().collect();
            out["providers_not_routed"] = json!(skipped);
            out
        };
        out["query"] = json!(query);
        out["category"] = json!(category);
        return reply(out);
    }
    Err(no_route_message(&category, &provider, &merge))
}

// ── check_sources ────────────────────────────────────────────────────────

/// Probe one batch: the SSRF guard first, then gossamer's liveness verdict.
fn probe_all(urls: &[String], probe: &str) -> Vec<J> {
    urls.iter()
        .map(|url| match guard(url) {
            Err(error) => json!({
                "url": url,
                "status": "blocked",
                "alive": false,
                "http_status": J::Null,
                "error": error,
            }),
            Ok(url) => {
                let outcome = gossamer::service::liveness::probe_liveness(&url, PROBE_TIMEOUT_SECONDS, probe);
                let status = outcome.get("http_status").and_then(J::as_i64);
                let error = outcome.get("error").and_then(J::as_str).map(str::to_string);
                gossamer::service::liveness::liveness_result(&url, status, error.as_deref())
            }
        })
        .collect()
}

async fn check_sources(a: &Args) -> Result<String, String> {
    let mode = arg_choice(a, "mode", "status", &["status", "content"])?;
    let plan = gossamer::mcp_dispatch::check_sources_plan(Some(&mode), a.get("urls"), "array");
    if let Some(error) = plan.get("error").and_then(J::as_str) {
        return Err(format!("{error}."));
    }
    let listed: Vec<String> = plan
        .get("urls")
        .and_then(J::as_array)
        .map(|items| items.iter().filter_map(J::as_str).map(str::to_string).collect())
        .unwrap_or_default();
    if listed.is_empty() {
        return Err(format!(
            "check_sources needs `urls`: at least one http(s) URL, as strings or {{url}} objects \
             (up to {MAX_URLS})."
        ));
    }
    if listed.len() > MAX_URLS {
        return Err(format!("check_sources probes at most {MAX_URLS} URLs at a time; got {}.", listed.len()));
    }
    let probe = plan.get("probe").and_then(J::as_str).unwrap_or("head").to_string();
    let probing = probe.clone();
    let results = off_thread("check_sources", move || Ok(probe_all(&listed, &probing))).await?;
    let alive = results.iter().filter(|row| row.get("alive") == Some(&J::Bool(true))).count();
    reply(json!({
        "mode": mode,
        "probe": probe,
        "results": results,
        "total": results.len(),
        "alive": alive,
    }))
}

// ── inspect_html_page ────────────────────────────────────────────────────

/// One fetched page: markdown, provenance, and the raw HTML the structured
/// route reads.
struct Page {
    html: String,
    markdown: String,
    links: Vec<(String, String)>,
    status: u16,
    final_url: String,
    content_type: Option<String>,
}

fn fetch_page(url: &str) -> Result<Page, String> {
    let url = guard(url)?;
    let (html, markdown, links, _hidden, meta) =
        gossamer::fetch::fetch_html_full_single(&url, MAX_LINKS as usize, PAGE_MAX_BYTES)
            .map_err(|error| error.message().to_string())?;
    Ok(Page { html, markdown, links, status: meta.0, final_url: meta.1, content_type: meta.2 })
}

fn links_json(links: &[(String, String)]) -> J {
    J::Array(links.iter().map(|(url, text)| json!({"url": url, "text": text})).collect())
}

/// The structured route: gossamer's own payload, over the bytes it rendered.
fn structured(page: &Page, url: &str) -> Result<J, String> {
    let tables = gossamer::tables::extract_tables(&page.html, 20, 200);
    let metadata: J = gossamer::metaextract::meta_extract_all(&page.html, Some(url))
        .parse()
        .map_err(|error| format!("page metadata could not be read: {error}"))?;
    Ok(gossamer::document::structured_html_payload(
        &page.markdown,
        &links_json(&page.links),
        &metadata,
        &page.final_url,
        MAX_LINKS,
        &tables,
    ))
}

/// The markdown route: a `query` focuses the sections that answer it, else
/// `offset`/`max_chunks` page through the full text.
fn sliced(a: &Args, markdown: &str) -> J {
    let offset = util::i(a, "offset", 0).max(0) as usize;
    let max_chunks = util::i(a, "max_chunks", 1).clamp(1, 5) as usize;
    let max_tokens = util::i(a, "max_tokens", 4000).clamp(0, 8000);
    if let Some(query) = arg_opt(a, "query") {
        if let Some(selected) =
            gossamer::sections::select_relevant_sections(markdown, &query, SECTION_MAX_CHARS)
        {
            return json!({
                "text": selected.markdown,
                "focus": query,
                "sections_total": selected.total_sections,
                "sections_selected": selected.selected_count,
                "anchors": selected.anchors,
                "chars_total": char_count(markdown),
                "next_offset": J::Null,
            });
        }
    }
    let (chunk_chars, _) = gossamer::budget::content_split(OUTPUT_LIMIT as i64 / 2, max_tokens, 0.0);
    let chunk = chunk_chars.clamp(1_000, OUTPUT_LIMIT / 2);
    let total = char_count(markdown);
    let start = offset.min(total);
    let end = start.saturating_add(chunk.saturating_mul(max_chunks)).min(total);
    json!({
        "text": char_slice(markdown, start, end),
        "focus": J::Null,
        "chars_total": total,
        "next_offset": if end < total { json!(end) } else { J::Null },
    })
}

async fn inspect_html_page(sb: &Arc<Sandbox>, a: &Args) -> Result<String, String> {
    let url = arg_text(a, "url");
    if url.is_empty() {
        return Err("inspect_html_page needs `url`: the absolute http(s) address of the page to \
                    read."
            .into());
    }
    let use_smart = arg_choice(a, "use_smart", "auto", &["auto", "browser", "static"])?;
    let want_structured = util::b(a, "structured", false);
    // The store directory is checked before the request: a refused path must
    // not cost a network call, and must never be half-written.
    let store = match arg_opt(a, "store_dir") {
        Some(dir) if !want_structured => Some(checked_dir(sb, &dir)?),
        _ => None,
    };
    let target = url.clone();
    let page = off_thread("inspect_html_page", move || fetch_page(&target)).await?;
    let route =
        gossamer::mcp_dispatch::inspect_route(want_structured, store.as_ref().map(|dir| dir.rel.as_str()));
    let mut out = json!({
        "url": url,
        "final_url": page.final_url,
        "http_status": page.status,
        "content_type": page.content_type,
        "route": route,
        "rendered": if use_smart == "browser" { "static" } else { use_smart.as_str() },
        "links": page.links.iter().map(|(link, _)| link.clone()).take(MAX_LINKS as usize)
            .collect::<Vec<_>>(),
    });
    if want_structured {
        out["payload"] = structured(&page, &url)?;
        return reply(out);
    }
    if let (Some(fields), Some(object)) = (sliced(a, &page.markdown).as_object(), out.as_object_mut()) {
        for (key, value) in fields {
            object.insert(key.clone(), value.clone());
        }
    }
    if let Some(dir) = store {
        let name = format!("{}.md", stem_of(&stored_name(&page.final_url)));
        let text_path = checked_write(
            sb,
            &format!("{}/{name}", dir.rel.trim_end_matches('/')),
            page.markdown.as_bytes(),
        )?;
        out["stored"] = json!({
            "dir": dir.rel,
            "markdown_path": text_path.rel,
            "chars": char_count(&page.markdown),
            "resources": [],
            "note": "the page's markdown is stored; gossamer 0.14's Rust core does not fetch \
                     images here",
        });
    }
    reply(out)
}

// ── extract_document ─────────────────────────────────────────────────────

/// What gossamer's extractor will do with these bytes.
enum Format {
    Pdf,
    Office(String),
    Spreadsheet(String),
    Html,
    Feed,
    Text,
}

impl Format {
    fn label(&self) -> String {
        match self {
            Format::Pdf => "pdf".into(),
            Format::Office(ext) | Format::Spreadsheet(ext) => ext.clone(),
            Format::Html => "html".into(),
            Format::Feed => "feed".into(),
            Format::Text => "text".into(),
        }
    }

    fn pages_capable(&self) -> bool {
        matches!(self, Format::Pdf | Format::Spreadsheet(_))
    }

    fn structured_capable(&self) -> bool {
        matches!(self, Format::Pdf | Format::Office(_) | Format::Spreadsheet(_) | Format::Html)
    }
}

fn format_of(extension: &str, bytes: &[u8]) -> Result<Format, String> {
    // The signature wins: a PDF behind a `.php` URL is still a PDF.
    if bytes.starts_with(b"%PDF-") {
        return Ok(Format::Pdf);
    }
    match extension {
        "pdf" => Ok(Format::Pdf),
        "docx" | "pptx" | "doc" | "ppt" | "ods" => Ok(Format::Office(extension.to_string())),
        "xlsx" | "xls" | "xlsb" => Ok(Format::Spreadsheet(extension.to_string())),
        "html" | "htm" | "xhtml" => Ok(Format::Html),
        "xml" | "rss" | "atom" => Ok(Format::Feed),
        "txt" | "md" | "json" | "csv" | "" => Ok(Format::Text),
        other => {
            if std::str::from_utf8(bytes).is_ok() {
                return Ok(Format::Text);
            }
            Err(format!(
                "unsupported document format '.{other}'. Supported: pdf, docx, xlsx, pptx, xls, \
                 ppt, xlsb, ods, doc, html, xml/rss/atom and plain text."
            ))
        }
    }
}

/// The bytes a source names, and where they came from.
struct Source {
    bytes: Vec<u8>,
    /// The sandbox-relative path, or the URL after redirects.
    resolved: String,
    content_type: String,
    /// A local file over [`DOCUMENT_MAX_BYTES`]: read to the cap, and said so.
    truncated: bool,
}

/// Read a source: a public URL through the guard, or a file the sandbox checked.
fn read_source(sb: &Sandbox, source: &str) -> Result<Source, String> {
    if is_http(source) {
        return fetch_bytes(source);
    }
    if BARE_DOI.is_match(source) {
        let doi = source.trim_start_matches("doi:").trim();
        return fetch_bytes(&format!("https://doi.org/{}", urlencode(doi)));
    }
    // A non-http scheme is an SSRF question, not a path question: `file:///etc/passwd`
    // is refused by the guard, in the guard's own words.
    if gossamer::urls::has_scheme(source, None) {
        guard(source)?;
    }
    let r = sb.resolve(source, Access::Read)?;
    sb.check_extension(&r.path)?;
    if !r.path.is_file() {
        return Err(format!(
            "no file at '{}' in the sandbox; pass an http(s) URL, a DOI, or a path inside the \
             sandbox (web_download puts remote files in downloads/).",
            r.rel
        ));
    }
    let (bytes, truncated) = sb.read_capped(&r, 0, DOCUMENT_MAX_BYTES as u64)?;
    Ok(Source { bytes, resolved: r.rel.clone(), content_type: String::new(), truncated })
}

/// Bytes from a public URL: final URL, and content type.
fn fetch_bytes(url: &str) -> Result<Source, String> {
    let url = guard(url)?;
    let fetched = gossamer::fetch::fetch_public_binary(&url, FETCH_TIMEOUT_SECONDS, DOCUMENT_MAX_BYTES)
        .map_err(|error| error.message().to_string())?;
    Ok(Source {
        bytes: fetched.bytes,
        resolved: fetched.final_url,
        content_type: fetched.content_type.unwrap_or_default(),
        truncated: false,
    })
}

/// Extract one document's text or structured payload.
fn extract(bytes: &[u8], source: &str, resolved: &str, format: &Format, a: &Args) -> Result<J, String> {
    let tables_as = arg_choice(a, "tables_as", "json", &["json", "markdown", "csv"])?;
    let want_structured = util::b(a, "structured", false);
    let file_name = stored_name(if resolved.is_empty() { source } else { resolved });
    if want_structured && !format.structured_capable() {
        return Err(gossamer::document::structured_format_error(source, is_http(source))
            .unwrap_or_else(|| format!("structured extraction is not supported for {}.", format.label())));
    }
    if let Some(spec) = arg_opt(a, "pages") {
        if !format.pages_capable() {
            return Err(gossamer::document::page_selection_error(source, is_http(source))
                .unwrap_or_else(|| format!("page selection is not supported for {}.", format.label())));
        }
        let extension = format.label();
        let content = gossamer::document::document_page_range(bytes, &extension, &spec, source)?;
        return Ok(json!({
            "text": content.content,
            "structured": J::Null,
            "page_start": content.page_start,
            "page_end": content.page_end,
            "total_pages": content.total_pages,
        }));
    }
    if want_structured {
        let payload = match format {
            Format::Pdf => gossamer::document::pdf_structured_payload(bytes, &file_name, bytes.len() as u64)?,
            Format::Office(extension) | Format::Spreadsheet(extension) => {
                gossamer::document::office_structured_payload(
                    bytes,
                    extension,
                    &file_name,
                    bytes.len() as u64,
                )?
            }
            Format::Html => {
                let html = String::from_utf8_lossy(bytes).to_string();
                let (markdown, links, _removed) = gossamer::fetch::process_html(&html, resolved)
                    .map_err(|error| error.message().to_string())?;
                let tables = gossamer::tables::extract_tables(&html, 20, 200);
                let metadata: J =
                    gossamer::metaextract::meta_extract_all(&html, Some(resolved)).parse().unwrap_or(J::Null);
                let links = J::Array(links.iter().map(|url| json!({"url": url})).collect());
                gossamer::document::structured_html_payload(
                    &markdown, &links, &metadata, resolved, MAX_LINKS, &tables,
                )
            }
            _ => J::Null,
        };
        return Ok(json!({"structured": payload, "text": J::Null}));
    }
    let text = match format {
        Format::Pdf => gossamer::document::pdf_markdown(bytes)?,
        Format::Office(extension) => gossamer::document::office_markdown(bytes, extension)?,
        Format::Spreadsheet(extension) => {
            if tables_as == "json" {
                gossamer::document::office_markdown(bytes, extension)?
            } else {
                gossamer::document::spreadsheet_tables(bytes, extension, &tables_as)?
            }
        }
        Format::Html => {
            let html = String::from_utf8_lossy(bytes);
            gossamer::fetch::process_html(&html, resolved)
                .map(|(markdown, _links, _removed)| markdown)
                .map_err(|error| error.message().to_string())?
        }
        Format::Feed => {
            let xml = String::from_utf8_lossy(bytes);
            gossamer::document::xml_feed_text(&xml).unwrap_or_else(|| xml.to_string())
        }
        Format::Text => String::from_utf8_lossy(bytes).to_string(),
    };
    Ok(json!({"text": text, "structured": J::Null}))
}

async fn extract_document(sb: &Arc<Sandbox>, a: &Args) -> Result<String, String> {
    let source = arg_text(a, "source");
    if source.is_empty() {
        return Err("extract_document needs `source`: an http(s) URL, a bare DOI, or a file path \
                    inside the sandbox."
            .into());
    }
    // `tables_as` is validated by gossamer itself (`extract_validation`), so its
    // own message is the one the model reads; lowercasing keeps the values it
    // matches against exactly.
    let tables_as = arg_opt(a, "tables_as").unwrap_or_else(|| "json".into()).to_ascii_lowercase();
    let want_structured = util::b(a, "structured", false);
    let store = util::b(a, "store", false);
    let include_images = util::b(a, "include_images", false);
    // gossamer's own argument validation, message included.
    if let Some(payload) =
        gossamer::mcp_dispatch::extract_validation(&tables_as, include_images, want_structured, store)
    {
        return Err(payload
            .get("error")
            .and_then(J::as_str)
            .unwrap_or("invalid extract_document arguments")
            .to_string());
    }
    // A store target is checked before the document is fetched.
    let store_dir = match arg_opt(a, "store_dir") {
        Some(dir) => {
            if !store {
                return Err("`store_dir` is used only when `store` is true; pass store: true to \
                            write the bytes and the extracted text there."
                    .into());
            }
            Some(checked_dir(sb, &dir)?)
        }
        None if store => {
            return Err("`store: true` needs `store_dir`: the sandbox directory to write the \
                        bytes and the extracted text into."
                .into())
        }
        None => None,
    };
    // The source is read through the sandbox, so a local file is checked here.
    let reading = sb.clone();
    let wanted = source.clone();
    let read = off_thread("extract_document", move || read_source(&reading, &wanted)).await?;
    let Source { bytes, resolved, content_type, truncated } = read;
    let bytes = Arc::new(bytes);
    let extension = if is_http(&resolved) { extension_of(&resolved) } else { extension_of(&source) };
    let format = format_of(&extension, &bytes)?;
    let format_label = format.label();
    let (args, from_source, from_resolved) = (a.clone(), source.clone(), resolved.clone());
    let extracting = bytes.clone();
    let extracted = off_thread("extract_document", move || {
        extract(&extracting, &from_source, &from_resolved, &format, &args)
    })
    .await?;
    let text = extracted.get("text").and_then(J::as_str).unwrap_or_default().to_string();
    let mut out = json!({
        "source": source,
        "resolved": resolved,
        "format": format_label,
        "content_type": if content_type.is_empty() { J::Null } else { json!(content_type) },
        "bytes": bytes.len(),
        "chars": char_count(&text),
        "truncated": truncated,
        "text": if text.is_empty() { J::Null } else { json!(text) },
        "structured": extracted.get("structured").cloned().unwrap_or(J::Null),
    });
    for key in ["page_start", "page_end", "total_pages"] {
        if let Some(value) = extracted.get(key) {
            out[key] = value.clone();
        }
    }
    if let Some(dir) = store_dir {
        let name = stored_name(if resolved.is_empty() { &source } else { &resolved });
        let stem = stem_of(&name);
        let prefix = dir.rel.trim_end_matches('/').to_string();
        let path: &Path = &dir.path;
        let _held = PathLocks::global().write(&[path]).await;
        let bytes_path = checked_write(sb, &format!("{prefix}/{name}"), &bytes)?;
        let text_path = checked_write(sb, &format!("{prefix}/{stem}.md"), text.as_bytes())?;
        out["stored"] = json!({
            "dir": dir.rel,
            "bytes_path": bytes_path.rel,
            "text_path": text_path.rel,
            "bytes": bytes.len(),
            "chars": char_count(&text),
            "resources": [],
            "note": if include_images {
                "images: gossamer 0.14's Rust core extracts text only, so none were written"
            } else {
                "images were not requested"
            },
        });
    }
    reply(out)
}

// ── web_download ─────────────────────────────────────────────────────────

/// What one download produced, before it is written into the sandbox.
struct Downloaded {
    bytes: Vec<u8>,
    status: u16,
    final_url: String,
    content_type: Option<String>,
    resumed: bool,
}

/// Ask the address itself for the bytes from *offset* on, following no
/// redirect: where a redirect leads has not been checked. `None` when the
/// server does anything but continue the file, so the caller takes the checked
/// path from the start.
fn continue_download(url: &str, offset: usize, max_bytes: usize) -> Result<Option<Downloaded>, String> {
    let unfinished = |error: reqwest::Error| format!("the download did not finish: {error}");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|error| format!("the download could not start: {error}"))?;
    runtime.block_on(async {
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(std::time::Duration::from_secs_f64(FETCH_TIMEOUT_SECONDS))
            .build()
            .map_err(unfinished)?;
        let mut response = client
            .get(url)
            .header(reqwest::header::RANGE, format!("bytes={offset}-"))
            .send()
            .await
            .map_err(unfinished)?;
        let header = |name: reqwest::header::HeaderName| {
            response.headers().get(name).and_then(|value| value.to_str().ok()).map(str::to_string)
        };
        let continues = header(reqwest::header::CONTENT_RANGE)
            .is_some_and(|range| range.trim().starts_with(&format!("bytes {offset}-")));
        if response.status() != reqwest::StatusCode::PARTIAL_CONTENT || !continues {
            return Ok(None);
        }
        let content_type = header(reqwest::header::CONTENT_TYPE);
        let mut bytes = Vec::new();
        while let Some(chunk) = response.chunk().await.map_err(unfinished)? {
            if bytes.len() + chunk.len() > max_bytes {
                return Err(format!("the rest of the file is larger than the limit of {max_bytes} bytes."));
            }
            bytes.extend_from_slice(&chunk);
        }
        Ok(Some(Downloaded { bytes, status: 206, final_url: url.to_string(), content_type, resumed: true }))
    })
}

fn download(url: &str, offset: usize, max_bytes: usize) -> Result<Downloaded, String> {
    if offset > 0 {
        if let Some(rest) = continue_download(url, offset, max_bytes)? {
            return Ok(rest);
        }
    }
    // The primary path: gossamer's SSRF-validated resource transport, which
    // re-checks every redirect hop.
    let fetched = gossamer::fetch::fetch_public_binary(url, FETCH_TIMEOUT_SECONDS, max_bytes)
        .map_err(|error| error.message().to_string())?;
    Ok(Downloaded {
        bytes: fetched.bytes,
        status: fetched.status,
        final_url: fetched.final_url,
        content_type: fetched.content_type,
        resumed: false,
    })
}

/// One attempt at a candidate URL, as the model reads it.
fn attempt_row(url: &str, error: Option<String>) -> J {
    json!({"url": url, "error": error})
}

/// Try each candidate in order until one downloads and validates.
///
/// Every candidate passes the SSRF guard first — a mirror is not a reason to
/// skip it — and gossamer's own `validate_finished_file` decides whether the
/// bytes are the file the caller asked for (a PDF signature, a minimum size).
fn try_candidates(
    candidates: &[String],
    offset: usize,
    max_bytes: usize,
    min_bytes: i64,
    wants_pdf: bool,
) -> (Option<Downloaded>, Vec<J>) {
    let mut attempts = Vec::new();
    for candidate in candidates {
        let url = match guard(candidate) {
            Ok(url) => url,
            Err(error) => {
                attempts.push(attempt_row(candidate, Some(error)));
                continue;
            }
        };
        let fetched = match download(&url, offset, max_bytes) {
            Ok(fetched) => fetched,
            Err(error) => {
                attempts.push(attempt_row(candidate, Some(error)));
                continue;
            }
        };
        if let Some(payload) = gossamer::downloader::validate_finished_file(
            Some(&fetched.bytes),
            fetched.bytes.get(..512),
            fetched.content_type.as_deref(),
            fetched.bytes.len() as i64,
            min_bytes,
            wants_pdf,
            fetched.status as i64,
            &fetched.final_url,
        ) {
            let message = payload
                .get("message")
                .and_then(J::as_str)
                .unwrap_or("the downloaded file did not validate")
                .to_string();
            attempts.push(attempt_row(candidate, Some(message)));
            continue;
        }
        attempts.push(attempt_row(candidate, None));
        return (Some(fetched), attempts);
    }
    (None, attempts)
}

async fn web_download(sb: &Arc<Sandbox>, a: &Args) -> Result<String, String> {
    let source = arg_text(a, "source");
    if source.is_empty() {
        return Err("web_download needs `source`: the http(s) URL of the file to save.".into());
    }
    // The destination is resolved and checked before the first request: an
    // escaping path never costs a download, and a read-only sandbox refuses
    // here rather than once the bytes have arrived.
    let Some(raw_target) = arg_opt(a, "output_path") else {
        return Err("`output_path` is required: a file path inside the sandbox (a bare name \
                    lands in downloads/)."
            .into());
    };
    let target = checked_target(sb, &raw_target)?;
    let max_bytes = match util::i(a, "max_bytes", 0) {
        0 => DOWNLOAD_MAX_BYTES,
        other => (other.max(1) as usize).min(DOWNLOAD_MAX_BYTES),
    };
    let min_bytes = util::i(a, "min_bytes", 1).max(0);
    let expected_format = arg_choice(a, "expected_format", "auto", &["auto", "pdf"])?;
    let overwrite = util::b(a, "overwrite", false);
    let resume = util::b(a, "resume", false);
    let wants_pdf =
        expected_format == "pdf" || (expected_format == "auto" && extension_of(&target.rel) == "pdf");
    let existing = std::fs::metadata(&target.path).ok().map(|meta| meta.len() as usize);
    if existing.is_some() && !overwrite && !resume {
        return Err(format!(
            "'{}' already exists; pass overwrite: true to replace it, or resume: true to \
             continue it.",
            target.rel
        ));
    }
    let offset = if resume { existing.unwrap_or(0) } else { 0 };
    // gossamer's own candidate plan: the source first, then the caller's
    // mirrors, deduplicated and in order.
    // Passed through as given: gossamer's plan is what refuses a mirror list
    // that is not a list, in its own words.
    let fallbacks = a.get("fallback_urls").cloned().unwrap_or_else(|| J::Array(Vec::new()));
    let candidates = gossamer::downloader::candidate_list(Some(&J::String(source.clone())), Some(&fallbacks))
        .map_err(|error| error.replace('\0', ": "))?;
    let planned = candidates.clone();
    let (fetched, attempts) = off_thread("web_download", move || {
        Ok(try_candidates(&planned, offset, max_bytes, min_bytes, wants_pdf))
    })
    .await?;
    let Some(fetched) = fetched else {
        let tried: Vec<&str> =
            attempts.iter().filter_map(|row| row.get("error").and_then(J::as_str)).collect();
        return Err(format!("the download failed for every candidate. {}", tried.join("; ")));
    };
    let path: &Path = &target.path;
    let _held = PathLocks::global().write(&[path]).await;
    let written = if fetched.resumed {
        let r = sb.resolve(&target.rel, Access::Write)?;
        let mut file = sb.open_append(&r)?;
        file.write_all(&fetched.bytes).map_err(|e| format!("cannot continue '{}': {e}", r.rel))?;
        file.sync_all().map_err(|e| format!("cannot continue '{}': {e}", r.rel))?;
        r
    } else {
        checked_write(sb, &target.rel, &fetched.bytes)?
    };
    reply(json!({
        "saved": written.rel,
        "source": source,
        "final_url": fetched.final_url,
        "http_status": fetched.status,
        "content_type": fetched.content_type,
        "bytes": fetched.bytes.len(),
        "expected_format": expected_format,
        "resumed": fetched.resumed,
        "attempts": attempts,
    }))
}

// ── the catalog ──────────────────────────────────────────────────────────

/// The six web tools over *sb*, every one of them [`Floor::External`].
///
/// `web_download` is also `sequential`: it is the one that writes, and two
/// downloads racing into one directory is not a thing an agent needs.
pub fn web_tools(sb: Arc<Sandbox>) -> Vec<Arc<dyn Tool>> {
    let inspect_sb = sb.clone();
    let extract_sb = sb.clone();
    let download_sb = sb;

    vec![
        FnTool::new(
            "web_search",
            "Search the public web (the query leaves this machine). Provider hits come back as \
             title/url/snippet; search_only=false also fetches the top `depth` pages as \
             markdown. Prefer research_by_category when the question is papers, case law, \
             patents, market data or places -- it routes to the right provider.",
            object(
                &[
                    ("query", string("The search phrase.")),
                    (
                        "search_only",
                        boolean(
                            "true returns provider hits only; false also fetches up to `depth` \
                             pages as markdown.",
                            true,
                        ),
                    ),
                    (
                        "max_results",
                        integer("Maximum provider hits to return.", 5, Some(1), Some(MAX_RESULTS)),
                    ),
                    (
                        "depth",
                        integer("Pages fetched when search_only=false; keep it small.", 3, Some(1), Some(5)),
                    ),
                    (
                        "max_tokens",
                        integer(
                            "Token budget for each fetched page's excerpt (0 = the whole \
                             per-page budget). Ignored when search_only=true.",
                            0,
                            Some(0),
                            Some(8000),
                        ),
                    ),
                    (
                        "provider",
                        json!({
                            "type": "string",
                            "enum": SEARCH_PROVIDERS,
                            "default": "duckduckgo",
                            "description": "Search engine to use. Only duckduckgo has an \
                                            in-process transport in gossamer-web 0.14.",
                        }),
                    ),
                ],
                &["query"],
            ),
            |a: Args, _| async move { web_search(&a).await },
        )
        .floor(Floor::External)
        .timeout(FLIGHT_TIMEOUT)
        .arc(),
        FnTool::new(
            "research_by_category",
            "Classify-first research (the query leaves this machine): scholarly -> OpenAlex, \
             else general web search. `category` routes the query (scholarly, legal, patent, \
             financial, geo, general); `provider` picks a source inside it. Omit both `query` and \
             `category` to get the provider taxonomy. For shaky sources: check_sources the \
             candidates, then inspect_html_page or extract_document the winners.",
            object(
                &[
                    ("query", string("Keywords to research, not a sentence.")),
                    (
                        "category",
                        json!({
                            "type": "string",
                            "description": "Omit to auto-route the query.",
                        }),
                    ),
                    ("provider", string("Force a provider inside the category (see the taxonomy).")),
                    ("max_results", integer("Maximum results to return.", 5, Some(1), Some(MAX_RESULTS))),
                    ("filter", string("OpenAlex-native filter expression; valid only with openalex.")),
                    ("select", string("OpenAlex-native field projection; valid only with openalex.")),
                    ("title", string("OpenAlex title search; valid only with openalex.")),
                    ("author", string("OpenAlex author search; valid only with openalex.")),
                    ("providers", strings("Scholarly only: search these in turn and merge (max 4).")),
                ],
                &["query"],
            ),
            |a: Args, _| async move { research_by_category(&a).await },
        )
        .floor(Floor::External)
        .timeout(FLIGHT_TIMEOUT)
        .arc(),
        FnTool::new(
            "check_sources",
            "Probe whether URLs are reachable before spending a fetch on them. Every URL goes \
             through the SSRF guard first; `status` is a HEAD probe, `content` a GET for hosts \
             that reject HEAD. Never cached: it measures liveness, so a repeat may differ.",
            object(
                &[
                    ("urls", strings("The URLs to probe: strings, or {url} objects (up to 20).")),
                    (
                        "mode",
                        json!({
                            "type": "string",
                            "enum": ["status", "content"],
                            "default": "status",
                            "description": "'status' = HEAD probe; 'content' = GET for hosts \
                                            that reject HEAD.",
                        }),
                    ),
                ],
                &["urls"],
            ),
            |a: Args, _| async move { check_sources(&a).await },
        )
        .floor(Floor::External)
        .timeout(FLIGHT_TIMEOUT)
        .arc(),
        FnTool::new(
            "inspect_html_page",
            "Fetch one page as markdown with follow-up links and provenance (static fetch; \
             JS-walled pages may fail). Pass `query` to keep only the sections that answer it, \
             or `offset`/`max_chunks` to page through long text. `structured` returns metadata, \
             tables and links instead; `store_dir` saves the markdown inside the sandbox.",
            object(
                &[
                    ("url", string("The absolute http(s) address of the page to read.")),
                    (
                        "use_smart",
                        json!({
                            "type": "string",
                            "enum": ["auto", "browser", "static"],
                            "default": "auto",
                            "description": "Render strategy hint. gossamer 0.14's Rust core \
                                            fetches statically, so 'browser' is reported back as \
                                            'static'.",
                        }),
                    ),
                    ("query", string("Focus slice: only the most relevant sections return.")),
                    (
                        "offset",
                        integer(
                            "Character offset to start from; pass the previous next_offset.",
                            0,
                            Some(0),
                            None,
                        ),
                    ),
                    (
                        "max_chunks",
                        integer("Consecutive budget-sized chunks to return.", 1, Some(1), Some(5)),
                    ),
                    (
                        "max_tokens",
                        integer("Token-budget hint per chunk (0 = the tool's own).", 0, Some(0), Some(8000)),
                    ),
                    ("structured", boolean("Return metadata, tables and links instead of markdown.", false)),
                    (
                        "store_dir",
                        string("When set, save the full page markdown under this sandbox directory."),
                    ),
                ],
                &["url"],
            ),
            move |a: Args, _| {
                let sb = inspect_sb.clone();
                async move { inspect_html_page(&sb, &a).await }
            },
        )
        .floor(Floor::External)
        .timeout(LONG_FLIGHT)
        .arc(),
        FnTool::new(
            "extract_document",
            "Extract text and tables from a document URL, a bare DOI, or a file inside the \
             sandbox (PDF, DOCX/XLSX/PPTX and legacy DOC/XLS/PPT, text formats, feeds). Page \
             large PDFs with `pages`. `structured` returns gossamer's parsed payload; `store` \
             writes the bytes and the extracted text under a sandbox directory.",
            object(
                &[
                    ("source", string("An http(s) URL, a bare DOI, or a file path inside the sandbox.")),
                    ("pages", string("PDF 1-based page range ('10-20', '10-', '-20'); sheets for XLSX.")),
                    ("structured", boolean("Return a parsed document payload instead of plain text.", false)),
                    ("store", boolean("Write the original bytes and the extracted text to disk.", false)),
                    ("store_dir", string("The sandbox directory to write into; used only with store=true.")),
                    ("include_images", boolean("PDF only; requires store=true.", false)),
                    (
                        "tables_as",
                        json!({
                            "type": "string",
                            "enum": ["json", "markdown", "csv"],
                            "default": "json",
                            "description": "Spreadsheet rendering; body tables are markdown \
                                            regardless.",
                        }),
                    ),
                    (
                        "prefer_jats",
                        boolean(
                            "Prefer publisher full text for DOI-resolvable sources where the \
                             engine can.",
                            true,
                        ),
                    ),
                ],
                &["source"],
            ),
            move |a: Args, _| {
                let sb = extract_sb.clone();
                async move { extract_document(&sb, &a).await }
            },
        )
        .floor(Floor::External)
        .timeout(LONG_FLIGHT)
        .arc(),
        FnTool::new(
            "web_download",
            "Save a remote file inside the sandbox for the file tools to read: a bare file name \
             lands in downloads/<name>, a path stays sandbox-relative. Byte-capped and \
             PDF-signature-checked; resume continues a partial file. The SSRF guard runs on the \
             URL and the sandbox on the destination, both before the request.",
            object(
                &[
                    ("source", string("The absolute http(s) URL of the file to save.")),
                    (
                        "output_path",
                        string(
                            "A bare file name (saved as downloads/<name>) or a sandbox-relative \
                             path. Never outside the sandbox root.",
                        ),
                    ),
                    ("min_bytes", integer("Minimum accepted file size in bytes.", 1, Some(1), None)),
                    (
                        "max_bytes",
                        integer("Maximum bytes to save (0 = the tool's own cap).", 0, Some(0), None),
                    ),
                    (
                        "expected_format",
                        json!({
                            "type": "string",
                            "enum": ["auto", "pdf"],
                            "default": "auto",
                            "description": "'auto' checks the PDF signature when the target ends \
                                            in .pdf; 'pdf' always checks it.",
                        }),
                    ),
                    ("overwrite", boolean("Replace an existing destination.", false)),
                    ("resume", boolean("Continue an existing partial file.", false)),
                    (
                        "fallback_urls",
                        strings(
                            "Ordered mirror URLs to try after the primary one, each checked by \
                             the same SSRF guard and validated like the primary.",
                        ),
                    ),
                ],
                &["source", "output_path"],
            ),
            move |a: Args, _| {
                let sb = download_sb.clone();
                async move { web_download(&sb, &a).await }
            },
        )
        .floor(Floor::External)
        .sequential()
        .timeout(LONG_FLIGHT)
        .arc(),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A server that gives every request *answer*, and counts them.
    fn server(answer: String) -> (String, Arc<std::sync::atomic::AtomicUsize>) {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/file", listener.local_addr().unwrap());
        let asked = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let count = asked.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let mut stream = stream.unwrap();
                count.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let _ = stream.read(&mut [0; 4096]);
                let _ = stream.write_all(answer.as_bytes());
            }
        });
        (url, asked)
    }

    fn answer(head: &str, body: &str) -> String {
        format!("HTTP/1.1 {head}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len())
    }

    #[test]
    fn a_resumed_download_follows_no_redirect() {
        let (secret, asked) = server(answer("206 Partial Content\r\nContent-Range: bytes 3-8/9", "secret"));
        let (url, _) = server(answer(&format!("302 Found\r\nLocation: {secret}"), ""));
        assert!(continue_download(&url, 3, 100).unwrap().is_none());
        assert_eq!(asked.load(std::sync::atomic::Ordering::SeqCst), 0, "the target was never asked");
    }

    #[test]
    fn a_resumed_download_takes_only_the_rest_of_the_file() {
        let (url, _) = server(answer("206 Partial Content\r\nContent-Range: bytes 3-8/9", "defghi"));
        let rest = continue_download(&url, 3, 100).unwrap().expect("the rest");
        assert_eq!((rest.bytes.as_slice(), rest.resumed), (b"defghi".as_slice(), true));
        assert!(continue_download(&url, 3, 5).is_err(), "over the limit");
        assert!(continue_download(&url, 4, 100).unwrap().is_none(), "another part of the file");
        let (whole, _) = server(answer("200 OK", "abcdefghi"));
        assert!(continue_download(&whole, 3, 100).unwrap().is_none(), "the server sent all of it");
    }

    #[test]
    fn the_guard_refuses_before_any_socket_is_opened() {
        // A literal address needs no DNS, so these answers are deterministic
        // even on a host with no network at all.
        for url in [
            "http://127.0.0.1:8080/secret",
            "http://169.254.169.254/latest/meta-data/",
            "http://10.0.0.1/",
            "http://[::1]/",
        ] {
            let error = guard(url).expect_err("a private address is refused");
            assert!(error.contains("not a public address"), "{url}: {error}");
            assert!(error.contains("SSRF guard"), "{url}: {error}");
        }
        let error = guard("file:///etc/passwd").expect_err("a file URL is refused");
        assert!(error.contains("not allowed for fetching"), "{error}");
        let error = guard("http://localhost/admin").expect_err("localhost is refused");
        assert!(error.contains("internal name"), "{error}");
        assert!(guard("https://example.com/page").is_ok(), "a public URL passes");
        assert!(guard("").unwrap_err().contains("a URL is required"));
    }

    #[test]
    fn a_source_name_becomes_one_safe_file_name() {
        assert_eq!(stored_name("docs/notes.txt"), "notes.txt");
        assert_eq!(stored_name("https://x.test/a/b.pdf?token=1#page"), "b.pdf");
        assert_eq!(stored_name("https://x.test/"), "document");
        assert_eq!(stored_name(".."), "document");
        assert_eq!(stored_name("a b:c.pdf"), "a_b_c.pdf");
        assert_eq!(stem_of("notes.txt"), "notes");
        assert_eq!(stem_of("notes"), "notes");
        assert_eq!(extension_of("https://x.test/a/b.PDF?x=1"), "pdf");
        assert_eq!(extension_of("docs/notes"), "");
        assert_eq!(extension_of(r"C:\docs\deck.pptx"), "pptx");
    }

    #[test]
    fn the_openalex_query_string_is_encoded() {
        assert_eq!(urlencode("graphene oxide"), "graphene%20oxide");
        assert_eq!(urlencode("10.1234/a b"), "10.1234%2Fa%20b");
        assert_eq!(urlencode("a-b_c.d~e"), "a-b_c.d~e");
    }

    #[test]
    fn a_bare_name_is_a_downloads_file_and_a_path_stays_relative() {
        let tmp = tempfile::tempdir().unwrap();
        let sb = Sandbox::open(tmp.path()).unwrap();
        assert_eq!(checked_target(&sb, "f.pdf").unwrap().rel, "downloads/f.pdf");
        assert_eq!(checked_target(&sb, "out/f.pdf").unwrap().rel, "out/f.pdf");
        for escape in ["../f.pdf", "..", ".", ""] {
            let error = checked_target(&sb, escape).expect_err("refused");
            assert!(
                error.contains("not covered by any granted permission")
                    || error.contains("is a directory")
                    || error.contains("output_path"),
                "{escape}: {error}"
            );
        }
        assert!(checked_target(&sb, &tmp.path().to_string_lossy()).is_err(), "the root is not a file");
        assert!(checked_dir(&sb, "pages").unwrap().rel == "pages");
        assert!(tmp.path().join("pages").is_dir(), "the directory is created through the sandbox");
    }

    #[test]
    fn an_unknown_extension_is_only_text_when_the_bytes_are_text() {
        assert!(matches!(format_of("bin", b"plain ascii"), Ok(Format::Text)));
        assert!(format_of("bin", &[0xff, 0xfe, 0x00]).is_err());
        assert!(matches!(format_of("weird", b"%PDF-1.7"), Ok(Format::Pdf)));
        assert!(matches!(format_of("xlsx", b""), Ok(Format::Spreadsheet(_))));
        assert!(matches!(format_of("docx", b""), Ok(Format::Office(_))));
        assert!(matches!(format_of("html", b""), Ok(Format::Html)));
        assert!(matches!(format_of("rss", b""), Ok(Format::Feed)));
        assert_eq!(Format::Pdf.label(), "pdf");
        assert!(Format::Pdf.pages_capable() && Format::Pdf.structured_capable());
        assert!(!Format::Text.structured_capable());
    }

    #[test]
    fn a_reply_over_the_limit_is_cut_with_a_marker() {
        let short = reply(json!({"a": 1})).unwrap();
        assert_eq!(short, "{\"a\":1}");
        let long = reply(json!({"text": "x".repeat(OUTPUT_LIMIT + 10)})).unwrap();
        assert!(long.ends_with(&format!("… (truncated at {OUTPUT_LIMIT} chars)")));
        assert_eq!(char_count(&long), OUTPUT_LIMIT + "\n… (truncated at 20000 chars)".chars().count());
    }
}
