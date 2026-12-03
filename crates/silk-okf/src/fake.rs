// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! A scripted `okf serve`, for tests that must not need an `okf` binary.
//!
//! It speaks the parts of the 0.18 HTTP surface this crate uses — `/health`,
//! `/leases`, `/leases/{id}/renew`, `/leases/{id}`, `/ops/{op}`, `/jobs`,
//! `/jobs/{op}`, `/jobs/{id}`, `/jobs/{id}/cancel`, `/jobs/{id}/events` — in
//! `okf-ops/1`'s envelopes, on a real loopback socket, so the client's own
//! parsing, its token handling and its event stream are all exercised. It is
//! test-only (`#[cfg(test)]`): nothing here ships.
//!
//! The real daemon is covered by `tests/okf_gate.rs`, which is `#[ignore]`d and
//! needs an `okf` 0.18 binary.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{json, Value};

/// What the fake owner knows and answers.
pub struct State {
    pub db_path: String,
    pub version: String,
    pub contract: String,
    /// Answer a bearer token requirement on every route but `/health`.
    pub token: Option<String>,
    /// Report a lane whose pins disagree (`/health.pins`).
    pub pins_mismatch: bool,
    /// The `ttl` a lease carries.
    pub ttl: f64,
    /// How long `POST /leases` takes to answer: a lease the client is still
    /// taking when something else happens to it.
    pub lease_delay: Duration,
    leases: Vec<String>,
    renewals: u32,
    releases: u32,
    job_views: Vec<Value>,
    events: Vec<String>,
    op_data: HashMap<String, Value>,
    op_errors: HashMap<String, Value>,
    sequences: u32,
    seen: Vec<String>,
}

impl State {
    pub fn for_db(db: &Path) -> State {
        State {
            db_path: db.display().to_string(),
            version: "0.18.0".into(),
            contract: "okf-ops/1".into(),
            token: None,
            pins_mismatch: false,
            ttl: 60.0,
            lease_delay: Duration::ZERO,
            leases: Vec::new(),
            renewals: 0,
            releases: 0,
            job_views: Vec::new(),
            events: Vec::new(),
            op_data: HashMap::new(),
            op_errors: HashMap::new(),
            sequences: 0,
            seen: Vec::new(),
        }
    }
}

/// A fake owner on a loopback port, running on a thread until its owner drops.
pub struct FakeOwner {
    url: String,
    state: Arc<Mutex<State>>,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl FakeOwner {
    pub fn start(state: State) -> FakeOwner {
        let listener = TcpListener::bind("127.0.0.1:0").expect("a loopback port");
        listener.set_nonblocking(true).expect("non-blocking listener");
        let url = format!("http://{}", listener.local_addr().expect("local address"));
        let state = Arc::new(Mutex::new(state));
        let stop = Arc::new(AtomicBool::new(false));
        let thread = {
            let state = state.clone();
            let stop = stop.clone();
            std::thread::spawn(move || {
                while !stop.load(Ordering::SeqCst) {
                    match listener.accept() {
                        Ok((stream, _)) => answer(stream, &state),
                        Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(2));
                        }
                        Err(_) => return,
                    }
                }
            })
        };
        FakeOwner { url, state, stop, thread: Some(thread) }
    }

    pub fn url(&self) -> &str {
        &self.url
    }

    fn with<T>(&self, read: impl FnOnce(&State) -> T) -> T {
        read(&self.state.lock().expect("fake state"))
    }

    fn change<T>(&self, write: impl FnOnce(&mut State) -> T) -> T {
        write(&mut self.state.lock().expect("fake state"))
    }

    /// Leases a client holds right now.
    pub fn leases(&self) -> u64 {
        self.with(|state| state.leases.len() as u64)
    }

    /// A lease someone else holds (the `okf` CLI, `okf-mcp`).
    pub fn add_other_lease(&self) {
        self.change(|state| {
            state.leases.push("someone-else".into());
        });
    }

    /// Forget every lease, as a daemon that restarted, or one whose ttl ran
    /// out while the client was frozen, has: the client's next renewal is
    /// answered with an unknown lease, so it takes a new one.
    pub fn forget_leases(&self) {
        self.change(|state| state.leases.clear());
    }

    pub fn renewals(&self) -> u32 {
        self.with(|state| state.renewals)
    }

    pub fn releases(&self) -> u32 {
        self.with(|state| state.releases)
    }

    /// Whether anything asked the fake to stop on purpose: Silk must never do
    /// that, so this stays false in every test that runs a shutdown.
    pub fn killed(&self) -> bool {
        false
    }

    /// The next `GET /jobs/{id}/events` answers with `frame` (one SSE frame, the
    /// whole `event: …\ndata: …\n\n` text).
    pub fn push_event(&self, frame: impl Into<String>) {
        self.change(|state| state.events.push(frame.into()));
    }

    pub fn push_job(&self, view: Value) {
        self.change(|state| state.job_views.push(view));
    }

    /// `POST /ops/{op}` answers `data`.
    pub fn set_op_data(&self, op: &str, data: Value) {
        self.change(|state| {
            state.op_data.insert(op.to_string(), data);
        });
    }

    /// `POST /ops/{op}` answers an error envelope body.
    pub fn set_op_error(&self, op: &str, error: Value) {
        self.change(|state| {
            state.op_errors.insert(op.to_string(), error);
        });
    }

    /// The requests seen, as `"METHOD /path"`, oldest first.
    pub fn seen(&self) -> Vec<String> {
        self.with(|state| state.seen.clone())
    }
}

impl Drop for FakeOwner {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// Serve one request, then close: the client reconnects, as HTTP/1.1 with
/// `Connection: close` allows.
fn answer(mut stream: TcpStream, state: &Arc<Mutex<State>>) {
    // The listener is non-blocking so the accept loop can be stopped; on
    // Windows an accepted socket inherits that, and a non-blocking read here
    // would see `WouldBlock` for a request still in flight. One connection is
    // served at a time, so blocking reads are exactly right.
    let _ = stream.set_nonblocking(false);
    let Some(request) = read_request(&mut stream) else { return };
    let mut state = state.lock().expect("fake state");
    let (status, content_type, body) = route(&request, &mut state);
    let head = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(&body);
    let _ = stream.flush();
}

struct Request {
    method: String,
    path: String,
    authorization: Option<String>,
    body: String,
}

fn read_request(stream: &mut TcpStream) -> Option<Request> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let mut raw = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => raw.extend_from_slice(&chunk[..n]),
            Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(1));
                continue;
            }
            Err(_) => break,
        }
        let text = String::from_utf8_lossy(&raw).to_string();
        let Some(head_end) = text.find("\r\n\r\n") else { continue };
        let head = &text[..head_end];
        let length: usize = head
            .lines()
            .find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.eq_ignore_ascii_case("content-length").then(|| value.trim().parse().ok())?
            })
            .unwrap_or(0);
        if raw.len() >= head_end + 4 + length {
            break;
        }
    }
    let text = String::from_utf8_lossy(&raw).to_string();
    let head_end = text.find("\r\n\r\n")?;
    let head = &text[..head_end];
    let body = text.get(head_end + 4..).unwrap_or("").to_string();
    let mut lines = head.lines();
    let request_line = lines.next()?;
    let mut parts = request_line.split_whitespace();
    let method = parts.next()?.to_string();
    let path = parts.next()?.to_string();
    let authorization = lines.find_map(|line| {
        let (name, value) = line.split_once(':')?;
        name.eq_ignore_ascii_case("authorization").then(|| value.trim().to_string())
    });
    Some(Request { method, path, authorization, body })
}

fn route(request: &Request, state: &mut State) -> (&'static str, &'static str, Vec<u8>) {
    let json_type = "application/json";
    state.seen.push(format!("{} {}", request.method, request.path));
    // `/health` is open (OKF-7); everything else wants the token.
    let open = request.path.starts_with("/health");
    if !open {
        if let Some(token) = &state.token {
            let wanted = format!("Bearer {token}");
            if request.authorization.as_deref() != Some(wanted.as_str()) {
                return (
                    "401 Unauthorized",
                    json_type,
                    json!({"ok": false, "op": "", "data": null,
                           "error": {"code": "AUTH_REQUIRED", "message": "a bearer token is required",
                                     "fields": null, "remedy": "read <db>.serve.token"}})
                    .to_string()
                    .into_bytes(),
                );
            }
        }
    }
    let path = request.path.clone();
    let segments: Vec<&str> = path.trim_start_matches('/').split('/').collect();
    match (request.method.as_str(), segments.as_slice()) {
        ("GET", ["health"]) => ok("health", health(state)),
        ("POST", ["leases"]) => {
            if !state.lease_delay.is_zero() {
                // The client is still taking the lease: whatever it does with
                // the answer happens after this sleeps.
                std::thread::sleep(state.lease_delay);
            }
            state.sequences += 1;
            let id = format!("lease-{}", state.sequences);
            state.leases.push(id.clone());
            let client = serde_json::from_str::<Value>(&request.body)
                .ok()
                .and_then(|body| body.get("client").and_then(|c| c.as_str()).map(str::to_string))
                .unwrap_or_else(|| "test".into());
            ok("leases", json!({"lease_id": id, "ttl": state.ttl, "client": client}))
        }
        ("POST", ["leases", id, "renew"]) => {
            let id = id.to_string();
            if state.leases.contains(&id) {
                state.renewals += 1;
                ok("leases", json!({"lease_id": id, "ttl": state.ttl}))
            } else {
                bad_value(&format!("no lease {id}"))
            }
        }
        ("DELETE", ["leases", id]) => {
            let id = id.to_string();
            state.leases.retain(|held| held != &id);
            state.releases += 1;
            ok("leases", json!({}))
        }
        ("GET", ["jobs"]) => ok("jobs", Value::Array(state.job_views.clone())),
        ("GET", ["jobs", id]) => match state.job_views.iter().find(|view| view["id"] == *id) {
            Some(view) => ok("jobs", view.clone()),
            None => bad_value(&format!("no job {id}")),
        },
        ("POST", ["jobs", id, "cancel"]) => {
            let id = id.to_string();
            match state.job_views.iter_mut().find(|view| view["id"] == id) {
                Some(view) => {
                    view["status"] = json!("cancelled");
                    ok("jobs", view.clone())
                }
                None => bad_value(&format!("no job {id}")),
            }
        }
        ("POST", ["jobs", op]) => {
            let op = op.to_string();
            state.sequences += 1;
            let id = format!("job-{}", state.sequences);
            let view = json!({
                "id": id, "op": op, "status": "queued", "kwargs": {}, "phase": null,
                "done": 0, "total": 0, "submitted": 1, "started": null, "finished": null,
                "result": null, "error": null, "elapsed": 0.0,
                "progress": {"fraction": null, "done": 0, "total": 0, "message": null},
                "cancellable": true
            });
            state.job_views.push(view.clone());
            ok("jobs", json!({"job": id, "status": "queued", "op": view["op"]}))
        }
        ("GET", ["jobs", id, "events"]) => {
            let _ = id;
            let frames = std::mem::take(&mut state.events);
            let body = frames.join("");
            ("200 OK", "text/event-stream", body.into_bytes())
        }
        ("POST", ["ops", op]) => {
            let op = op.to_string();
            if let Some(error) = state.op_errors.get(&op) {
                let envelope = json!({"ok": false, "op": op, "data": null, "error": error});
                return (status_for(error), json_type, envelope.to_string().into_bytes());
            }
            let data = state.op_data.get(&op).cloned().unwrap_or_else(|| json!([]));
            ok(&op, data)
        }
        _ => (
            "404 Not Found",
            json_type,
            json!({"ok": false, "data": null, "error": {"code": "BAD_VALUE", "message": "no such route"}})
                .to_string()
                .into_bytes(),
        ),
    }
}

fn status_for(error: &Value) -> &'static str {
    match error.get("code").and_then(|code| code.as_str()) {
        Some("AUTH_REQUIRED") => "401 Unauthorized",
        Some("JOB_IN_PROGRESS") | Some("REEMBED_IN_PROGRESS") => "409 Conflict",
        _ => "200 OK",
    }
}

fn ok(op: &str, data: Value) -> (&'static str, &'static str, Vec<u8>) {
    let envelope = json!({"ok": true, "op": op, "data": data, "warnings": [], "error": null});
    ("200 OK", "application/json", envelope.to_string().into_bytes())
}

fn bad_value(message: &str) -> (&'static str, &'static str, Vec<u8>) {
    let envelope = json!({"ok": false, "op": "", "data": null,
                          "error": {"code": "BAD_VALUE", "message": message, "fields": null,
                                    "remedy": "use an id this owner answered with"}});
    ("400 Bad Request", "application/json", envelope.to_string().into_bytes())
}

fn health(state: &State) -> Value {
    let mut health = json!({
        "db_path": state.db_path,
        "created": true,
        "pid": std::process::id(),
        "ops": okfgraph::meta::ops::OP_NAMES,
        "contract": state.contract,
        "version": state.version,
        "features": ["embed", "external", "vision", "pdf", "producer-sqlite"],
        "op_catalog": okfgraph::meta::ops::op_catalog(),
        "auth": state.token.is_some(),
        "leases": state.leases.len(),
        "jobs": state.job_views.iter().filter(|view| view["status"] != json!("done")).count(),
        "idle_exit": 60.0,
    });
    if state.pins_mismatch {
        health["pins"] = json!({
            "embed": {"db_pin": "embroider/gemma@fp32:512", "engine_pin": "gguf/jina+p2514fb:768",
                      "engine_loaded": true, "match": false},
            "image": {"db_pin": null, "engine_pin": null, "engine_loaded": false, "match": null},
            "empty": false
        });
    }
    health
}
