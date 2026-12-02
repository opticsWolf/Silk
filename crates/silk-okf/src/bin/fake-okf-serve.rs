// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! A scripted `okf` **child process**, for the tests that need one.
//!
//! `src/fake.rs` answers every route that can be answered from inside the test
//! process. What it cannot do is be a process the manager starts: publish a
//! record whose `pid` is the child's, keep answering `/health` and the lease
//! routes from there, and exit on `--idle-exit`. That is the only shape in
//! which the start path (`spawn` → wait for *this* child's record → attach)
//! can be tested (G18: a record a crashed owner left behind used to be taken
//! for the child just spawned).
//!
//! ```text
//! fake-okf-serve --version --json
//! fake-okf-serve --db-path <db> [--settings <file>] serve --port 0 --idle-exit <secs>
//! ```
//!
//! It speaks `okf-ops/1`'s envelopes for `/health`, `POST /leases`,
//! `POST /leases/{id}/renew` and `DELETE /leases/{id}`; anything else is a
//! `BAD_VALUE` 404. It is test-only: the workspace does not publish its
//! crates, and nothing outside `tests/` names it.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use silk_okf::paths;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|arg| arg == "--version") {
        println!(
            "{}",
            json!({
                "version": okfgraph::VERSION,
                "contract": okfgraph::meta::ops::CONTRACT,
                "features": ["embed"],
                "ort": null,
                "lbug": null,
            })
        );
        return;
    }
    let Some(db) = flag(&args, "--db-path") else {
        eprintln!("fake-okf-serve: no --db-path");
        std::process::exit(2);
    };
    let idle = flag(&args, "--idle-exit").and_then(|text| text.parse::<u64>().ok()).unwrap_or(60).max(1);
    serve(paths::canonical(Path::new(&db)), Duration::from_secs(idle))
}

/// The value of `--name`, or of `--name=value`.
fn flag(args: &[String], name: &str) -> Option<String> {
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        if arg == name {
            return args.next().cloned();
        }
        if let Some(value) = arg.strip_prefix(&format!("{name}=")) {
            return Some(value.to_string());
        }
    }
    None
}

/// What this owner knows: its database, its record, who holds a lease, and
/// when it last answered anything.
struct Owner {
    db: PathBuf,
    record: PathBuf,
    idle: Duration,
    leases: Mutex<Vec<String>>,
    sequences: AtomicU64,
    last: Mutex<Instant>,
}

impl Owner {
    fn leases(&self) -> usize {
        self.leases.lock().expect("fake leases").len()
    }

    /// A request arrived: the idle clock starts again.
    fn touch(&self) {
        if let Ok(mut last) = self.last.lock() {
            *last = Instant::now();
        }
    }

    /// Leave, the way `okf serve --idle-exit` does: no record left behind, so
    /// the next start finds a clean graph.
    fn exit(&self) -> ! {
        let _ = std::fs::remove_file(&self.record);
        std::process::exit(0);
    }
}

fn serve(db: PathBuf, idle: Duration) -> ! {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("a loopback port");
    let port = listener.local_addr().expect("the bound address").port();
    let record = paths::record_path(&db);
    let owner = Arc::new(Owner {
        db,
        record: record.clone(),
        idle,
        leases: Mutex::new(Vec::new()),
        sequences: AtomicU64::new(0),
        last: Mutex::new(Instant::now()),
    });
    publish(&owner, port);

    // `--idle-exit`: with nobody attached and nothing asked, the owner goes.
    {
        let owner = owner.clone();
        std::thread::spawn(move || loop {
            std::thread::sleep(Duration::from_millis(25));
            let idle_for = owner.last.lock().map(|last| last.elapsed()).unwrap_or_default();
            if owner.leases() == 0 && idle_for >= owner.idle {
                owner.exit();
            }
        });
    }

    for stream in listener.incoming() {
        let Ok(stream) = stream else { break };
        answer(stream, &owner);
    }
    owner.exit();
}

/// Write the record the way a real owner does: atomically, so a reader sees a
/// whole record or no record.
fn publish(owner: &Owner, port: u16) {
    let text = json!({
        "format": 1,
        "url": format!("http://127.0.0.1:{port}"),
        "pid": std::process::id(),
        "db_path": owner.db.display().to_string(),
        "started_at": 1,
        "version": okfgraph::VERSION,
        "contract": okfgraph::meta::ops::CONTRACT,
        "auth": false,
    })
    .to_string();
    let temporary = owner.record.with_extension("json.tmp");
    std::fs::write(&temporary, text).expect("a record to write");
    std::fs::rename(&temporary, &owner.record).expect("the record to be published");
}

impl Drop for Owner {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.record);
    }
}

struct Request {
    method: String,
    path: String,
}

fn answer(mut stream: TcpStream, owner: &Owner) {
    let Some(request) = read_request(&mut stream) else { return };
    owner.touch();
    let (status, body) = route(&request, owner);
    let head = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(&body);
    let _ = stream.flush();
}

fn read_request(stream: &mut TcpStream) -> Option<Request> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let mut raw = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        let read = stream.read(&mut chunk).ok()?;
        if read == 0 {
            break;
        }
        raw.extend_from_slice(&chunk[..read]);
        let text = String::from_utf8_lossy(&raw).to_string();
        let Some(head_end) = text.find("\r\n\r\n") else { continue };
        let length: usize = text[..head_end]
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
    let mut lines = text[..head_end].lines();
    let mut parts = lines.next()?.split_whitespace();
    let method = parts.next()?.to_string();
    let path = parts.next()?.to_string();
    Some(Request { method, path })
}

fn route(request: &Request, owner: &Owner) -> (&'static str, Vec<u8>) {
    let segments: Vec<&str> = request.path.trim_start_matches('/').split('/').collect();
    match (request.method.as_str(), segments.as_slice()) {
        ("GET", ["health"]) => ok("health", health(owner)),
        ("POST", ["leases"]) => {
            let sequence = owner.sequences.fetch_add(1, Ordering::SeqCst) + 1;
            let id = format!("lease-{sequence}");
            owner.leases.lock().expect("fake leases").push(id.clone());
            ok("leases", json!({"lease_id": id, "ttl": 60.0}))
        }
        ("POST", ["leases", id, "renew"]) => {
            let held = owner.leases.lock().expect("fake leases").iter().any(|held| held == id);
            if held {
                ok("leases", json!({"lease_id": *id, "ttl": 60.0}))
            } else {
                ("400 Bad Request", bad_value(&format!("no lease {id}")))
            }
        }
        ("DELETE", ["leases", id]) => {
            owner.leases.lock().expect("fake leases").retain(|held| held != id);
            ok("leases", json!({}))
        }
        _ => (
            "404 Not Found",
            bad_value(&format!("fake-okf-serve has no route {} {}", request.method, request.path)),
        ),
    }
}

fn health(owner: &Owner) -> Value {
    json!({
        "db_path": owner.db.display().to_string(),
        "created": true,
        "pid": std::process::id(),
        "ops": [],
        "contract": okfgraph::meta::ops::CONTRACT,
        "version": okfgraph::VERSION,
        "features": ["embed"],
        "auth": false,
        "leases": owner.leases(),
        "jobs": 0,
        "idle_exit": owner.idle.as_secs_f64(),
    })
}

fn ok(op: &str, data: Value) -> (&'static str, Vec<u8>) {
    let envelope = json!({"ok": true, "op": op, "data": data, "warnings": [], "error": null});
    ("200 OK", envelope.to_string().into_bytes())
}

fn bad_value(message: &str) -> Vec<u8> {
    let envelope = json!({
        "ok": false, "op": "", "data": null,
        "error": {"code": "BAD_VALUE", "message": message, "fields": null, "remedy": null},
    });
    envelope.to_string().into_bytes()
}
