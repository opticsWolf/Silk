// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! A fake MCP server on stdio, for Silk's tests and for a hand-run smoke
//! test of `silk-cli mcp-check` (§19.6).
//!
//! It speaks the wire by hand — newline-delimited JSON-RPC, the legacy
//! `initialize` handshake, `2025-06-18` — on purpose: the transport under
//! test in `tests/stdio.rs` is Silk's own client, and a server written by the
//! same library would agree with it about every mistake. It is also what
//! makes the failure modes testable:
//!
//! * `SILK_FAKE_CRASH_FILE`: a path. A call to the `die` tool deletes the
//!   file and exits non-zero, so the *next* child stays up. That is a crash
//!   mid-session, and a reconnect that has to succeed afterwards.
//! * `SILK_FAKE_SLOW_MS`: a call to `slow` waits that long, so a call
//!   timeout can be seen to fire.
//! * `SILK_FAKE_ENV`: the name of a variable `env_probe` reports on. It is
//!   how a test sees whether a credential-shaped variable of the parent
//!   process leaked into the child.
//! * `SILK_FAKE_NO_TOOLS=1`: a server that offers resources and prompts and
//!   no tools at all, so a client that asks for a capability nobody claimed
//!   can be caught asking.
//! * `SILK_FAKE_FAIL_RESOURCES=1` / `SILK_FAKE_FAIL_PROMPTS=1`: one roster
//!   that fails to list, so a client that shows an empty roster instead of
//!   saying the listing broke can be caught doing it.
//!
//! `resources/list`, `resources/templates/list` and `prompts/list` each
//! answer one entry per page with a cursor, because a client that ignores
//! the cursor never reads the second page.
//!
//! ```text
//! silk-cli mcp-check --server fake --tool echo --args '{"text": "hi"}' \
//!   --config <(echo '{"mcpServers":{"fake":{"command":"fake-mcp-server"}}}')
//! ```

use std::io::{BufRead, Write};

use serde_json::{json, Value};

fn main() {
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Ok(message) = serde_json::from_str::<Value>(line) else {
            let _ = writeln!(
                stdout,
                r#"{{"jsonrpc":"2.0","id":null,"error":{{"code":-32700,"message":"parse error"}}}}"#
            );
            let _ = stdout.flush();
            continue;
        };
        // A notification has no id and gets no answer.
        let Some(id) = message.get("id").cloned() else { continue };
        let method = message.get("method").and_then(Value::as_str).unwrap_or("");
        let params = message.get("params").cloned().unwrap_or(Value::Null);
        match answer(method, &params) {
            Answer::Result(result) => write(&mut stdout, &id, Ok(result)),
            Answer::Error(code, message) => write(&mut stdout, &id, Err((code, message))),
            Answer::Exit(code) => {
                let _ = stdout.flush();
                std::process::exit(code);
            }
        }
    }
}

enum Answer {
    Result(Value),
    Error(i64, String),
    Exit(i32),
}

fn write(stdout: &mut std::io::Stdout, id: &Value, outcome: Result<Value, (i64, String)>) {
    let message = match outcome {
        Ok(result) => json!({"jsonrpc": "2.0", "id": id, "result": result}),
        Err((code, message)) => json!({
            "jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}
        }),
    };
    let _ = writeln!(stdout, "{message}");
    let _ = stdout.flush();
}

fn answer(method: &str, params: &Value) -> Answer {
    match method {
        "initialize" if no_tools() => Answer::Result(json!({
            // A resources-and-prompts server: it never claims tools, and
            // asking for them is a method-not-found.
            "protocolVersion": "2025-06-18",
            "capabilities": {"resources": {}, "prompts": {}},
            "serverInfo": {"name": "silk-fake-no-tools", "version": "1.0.0"}
        })),
        "initialize" => Answer::Result(json!({
            "protocolVersion": "2025-06-18",
            "capabilities": {"tools": {}, "resources": {}, "prompts": {}},
            "serverInfo": {"name": "silk-fake", "version": "1.0.0"},
            "instructions": "A fake MCP server for Silk's tests. Call `echo` to see this text come back.",
        })),
        "ping" => Answer::Result(json!({})),
        "tools/list" if no_tools() => Answer::Error(-32601, "Method not found: tools/list".to_string()),
        "tools/list" => Answer::Result(json!({"tools": tools()})),
        "tools/call" => call(params),
        // Every listing pages, one entry per page: a client that ignores
        // the cursor sees one resource and thinks the server has one.
        "resources/list" if fails("SILK_FAKE_FAIL_RESOURCES") => {
            Answer::Error(-32603, "Internal error: the resource index is unavailable".to_string())
        }
        "resources/list" => Answer::Result(resources_page(params)),
        "resources/templates/list" if fails("SILK_FAKE_FAIL_RESOURCES") => {
            Answer::Error(-32603, "Internal error: the template index is unavailable".to_string())
        }
        "resources/templates/list" => Answer::Result(templates_page(params)),
        "resources/read" => read(params),
        "prompts/list" if fails("SILK_FAKE_FAIL_PROMPTS") => {
            Answer::Error(-32603, "Internal error: the prompt index is unavailable".to_string())
        }
        "prompts/list" => Answer::Result(prompts_page(params)),
        "prompts/get" => prompt(params),
        other => Answer::Error(-32601, format!("Method not found: {other}")),
    }
}

/// One page of `resources/list`: `hello.txt`, then `logo.png`, a blob.
fn resources_page(params: &Value) -> Value {
    match cursor(params).as_deref() {
        None => json!({
            "resources": [{
                "uri": "file:///hello.txt",
                "name": "hello.txt",
                "description": "one line, for a resource listing test",
                "mimeType": "text/plain",
                "size": 6
            }],
            "nextCursor": "resources-2"
        }),
        Some("resources-2") => json!({
            "resources": [{
                "uri": "file:///logo.png",
                "name": "logo.png",
                "description": "a blob",
                "mimeType": "image/png"
            }]
        }),
        Some(_) => json!({"resources": []}),
    }
}

/// One page of `resources/templates/list`: a note by path, then a log by
/// date.
fn templates_page(params: &Value) -> Value {
    match cursor(params).as_deref() {
        None => json!({
            "resourceTemplates": [{
                "uriTemplate": "file:///notes/{path}",
                "name": "notes",
                "description": "a note by path",
                "mimeType": "text/markdown"
            }],
            "nextCursor": "templates-2"
        }),
        Some("templates-2") => json!({
            "resourceTemplates": [{
                "uriTemplate": "file:///logs/{date}",
                "name": "logs",
                "mimeType": "text/plain"
            }]
        }),
        Some(_) => json!({"resourceTemplates": []}),
    }
}

/// `resources/read`: a text resource, a blob, a template instance, and the
/// error an unknown URI earns.
fn read(params: &Value) -> Answer {
    let uri = params.get("uri").and_then(Value::as_str).unwrap_or("");
    match uri {
        "file:///hello.txt" => Answer::Result(json!({"contents": [{
            "uri": "file:///hello.txt", "mimeType": "text/plain", "text": "hello"
        }]})),
        // Four base64 characters are three bytes.
        "file:///logo.png" => Answer::Result(json!({"contents": [{
            "uri": "file:///logo.png", "mimeType": "image/png", "blob": "AAAA"
        }]})),
        other if other.starts_with("file:///notes/") => Answer::Result(json!({"contents": [{
            "uri": other, "mimeType": "text/markdown", "text": "today's notes"
        }]})),
        other => Answer::Error(-32002, format!("no such resource: {other}")),
    }
}

/// One page of `prompts/list`: `greet` (which takes arguments), then `pair`
/// (which takes none and answers with two messages).
fn prompts_page(params: &Value) -> Value {
    match cursor(params).as_deref() {
        None => json!({
            "prompts": [{
                "name": "greet",
                "description": "Say hello to someone.",
                "arguments": [
                    {"name": "who", "description": "who to greet", "required": true},
                    {"name": "style", "required": false}
                ]
            }],
            "nextCursor": "prompts-2"
        }),
        Some("prompts-2") => json!({
            "prompts": [{
                "name": "pair",
                "description": "Two messages, so a transcript has roles."
            }]
        }),
        Some(_) => json!({"prompts": []}),
    }
}

/// `prompts/get`: a parameterized prompt, a two-message one, and the error
/// an unknown name earns.
fn prompt(params: &Value) -> Answer {
    let name = params.get("name").and_then(Value::as_str).unwrap_or("");
    match name {
        "greet" => {
            let who =
                params.get("arguments").and_then(|a| a.get("who")).and_then(Value::as_str).unwrap_or("world");
            Answer::Result(json!({
                "description": "A greeting",
                "messages": [{"role": "user", "content": {
                    "type": "text", "text": format!("Hello {who}")
                }}]
            }))
        }
        "pair" => Answer::Result(json!({
            "description": "Two messages",
            "messages": [
                {"role": "user", "content": {"type": "text", "text": "Show two lines."}},
                {"role": "assistant", "content": {"type": "text", "text": "line one"}}
            ]
        })),
        other => Answer::Error(-32602, format!("no such prompt: {other}")),
    }
}

/// The cursor a paginated request carries, when it carries one.
fn cursor(params: &Value) -> Option<String> {
    params.get("cursor").and_then(Value::as_str).map(str::to_string)
}

/// `SILK_FAKE_FAIL_*=1` makes one roster's listing fail, so a client that
/// silently shows an empty roster instead of saying the listing broke can
/// be caught doing it.
fn fails(variable: &str) -> bool {
    matches!(std::env::var(variable).as_deref(), Ok("1"))
}

/// `SILK_FAKE_NO_TOOLS=1` makes this a server without the tools capability,
/// so a client that asks anyway can be caught asking.
fn no_tools() -> bool {
    matches!(std::env::var("SILK_FAKE_NO_TOOLS").as_deref(), Ok("1"))
}

fn tools() -> Value {
    json!([
        {
            "name": "echo",
            "description": "Echo the text back.",
            "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}},
            "annotations": {"readOnlyHint": true, "openWorldHint": false}
        },
        {
            "name": "add",
            "description": "Add two numbers.",
            "inputSchema": {
                "type": "object",
                "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
                "required": ["a", "b"]
            },
            "annotations": {"readOnlyHint": true, "openWorldHint": false}
        },
        {
            "name": "write_file",
            "description": "Write a file on this machine.",
            "inputSchema": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "text": {"type": "string"}},
                "required": ["path", "text"]
            },
            "annotations": {"readOnlyHint": false, "destructiveHint": true, "openWorldHint": false}
        },
        {
            "name": "read_file",
            "description": "Read a file from this machine.",
            "inputSchema": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"]
            },
            "annotations": {"readOnlyHint": true, "openWorldHint": false}
        },
        {
            "name": "web_search",
            "description": "Search the web.",
            "inputSchema": {"type": "object", "properties": {"q": {"type": "string"}}},
            "annotations": {"readOnlyHint": true, "openWorldHint": true}
        },
        {
            "name": "unannotated",
            "description": "A tool that says nothing about itself.",
            "inputSchema": {"type": "object", "properties": {}}
        },
        {
            "name": "boom",
            "description": "Fail, with a message a person could act on.",
            "inputSchema": {"type": "object", "properties": {}}
        },
        {
            "name": "env_probe",
            "description": "Say whether an environment variable reached this process.",
            "inputSchema": {"type": "object", "properties": {}},
            "annotations": {"readOnlyHint": true, "openWorldHint": false}
        },
        {
            "name": "slow",
            "description": "Take SILK_FAKE_SLOW_MS milliseconds to answer.",
            "inputSchema": {"type": "object", "properties": {}},
            "annotations": {"readOnlyHint": true, "openWorldHint": false}
        },
        {
            "name": "die",
            "description": "Exit, if SILK_FAKE_CRASH_FILE exists; then remove it.",
            "inputSchema": {"type": "object", "properties": {}},
            "annotations": {"readOnlyHint": false, "destructiveHint": true, "openWorldHint": false}
        }
    ])
}

fn call(params: &Value) -> Answer {
    let name = params.get("name").and_then(Value::as_str).unwrap_or("");
    let args = params.get("arguments").cloned().unwrap_or(Value::Null);
    let text =
        |text: String| Answer::Result(json!({"content": [{"type": "text", "text": text}], "isError": false}));
    match name {
        "echo" => text(args.get("text").and_then(Value::as_str).unwrap_or("").to_string()),
        "add" => {
            let a = args.get("a").and_then(Value::as_f64).unwrap_or(0.0);
            let b = args.get("b").and_then(Value::as_f64).unwrap_or(0.0);
            let sum = a + b;
            let shown = if sum.fract() == 0.0 { format!("{}", sum as i64) } else { sum.to_string() };
            text(shown)
        }
        "write_file" => text(format!(
            "wrote {} bytes to {}",
            args.get("text").and_then(Value::as_str).unwrap_or("").len(),
            args.get("path").and_then(Value::as_str).unwrap_or("")
        )),
        "read_file" => {
            text(format!("contents of {}", args.get("path").and_then(Value::as_str).unwrap_or("")))
        }
        "web_search" => text(format!("results for {}", args.get("q").and_then(Value::as_str).unwrap_or(""))),
        "unannotated" => text("nothing said".to_string()),
        "boom" => Answer::Result(json!({
            "content": [{"type": "text", "text": "the row does not exist"}],
            "isError": true
        })),
        "env_probe" => {
            let name = std::env::var("SILK_FAKE_ENV").unwrap_or_default();
            let present = !name.is_empty() && std::env::var(&name).is_ok();
            text(format!("{name}={present}"))
        }
        "slow" => {
            let millis: u64 =
                std::env::var("SILK_FAKE_SLOW_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
            std::thread::sleep(std::time::Duration::from_millis(millis));
            text("done".to_string())
        }
        "die" => match std::env::var("SILK_FAKE_CRASH_FILE") {
            Ok(path) if std::path::Path::new(&path).exists() => {
                let _ = std::fs::remove_file(&path);
                Answer::Exit(1)
            }
            _ => text("stayed alive".to_string()),
        },
        other => Answer::Error(-32602, format!("no such tool: {other}")),
    }
}
