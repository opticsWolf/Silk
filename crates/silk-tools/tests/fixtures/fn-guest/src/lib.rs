// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! A weave-fn 1.0 component whose functions probe what the host gives a
//! call: arithmetic, an error, a loop that never ends, memory past the cap,
//! the environment, the files it may read, write and list, a socket, memory
//! left by an earlier call, and a trap.
//!
//! Its functions are the ones `weave-fn/1.0`'s `conformance.json` names, so
//! the same scenarios run against Weave's fixture of this guest.

use std::sync::atomic::{AtomicU32, Ordering};

wit_bindgen::generate!({ path: "wit", world: "tool-component" });

struct FnGuest;

static CALLS: AtomicU32 = AtomicU32::new(0);

fn decl(name: &str, description: &str, params: &str, side_effects: bool) -> FnDecl {
    FnDecl {
        name: name.into(),
        description: description.into(),
        params_schema_json: params.into(),
        returns_schema_json: "{}".into(),
        side_effects,
    }
}

const PATH: &str = r#"{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}"#;
const ANY: &str = r#"{"type":"object"}"#;

fn text(args: &serde_json::Value, k: &str) -> Result<String, String> {
    args[k].as_str().map(str::to_string).ok_or(format!("{k} is not a string"))
}

impl Guest for FnGuest {
    fn list_functions() -> Vec<FnDecl> {
        vec![
            decl(
                "add",
                "a + b",
                r#"{"type":"object","properties":{"a":{"type":"number"},"b":{"type":"number"}},"required":["a","b"]}"#,
                false,
            ),
            decl("echo", "the arguments back", ANY, false),
            decl("fail", "always fails", ANY, false),
            decl("spin", "never returns", ANY, false),
            decl("grow", "asks for 256 MiB", ANY, false),
            decl("env", "counts environment variables", ANY, false),
            decl("read", "reads a file", PATH, false),
            decl("write", "writes a file", r#"{"type":"object"}"#, true),
            decl("list", "lists a directory", PATH, false),
            decl("net", "opens a TCP connection to the host", ANY, false),
            decl("calls", "how many calls this instance has seen", ANY, false),
            decl("panic", "panics in the guest", ANY, false),
        ]
    }

    fn call(name: String, args_json: String) -> Result<String, String> {
        let calls = CALLS.fetch_add(1, Ordering::Relaxed) + 1;
        let args: serde_json::Value = serde_json::from_str(&args_json).map_err(|e| e.to_string())?;
        match name.as_str() {
            "add" => {
                let n = |k: &str| args[k].as_f64().ok_or(format!("{k} is not a number"));
                Ok(serde_json::json!({ "sum": n("a")? + n("b")? }).to_string())
            }
            "echo" => Ok(args.to_string()),
            "fail" => Err("nope".into()),
            "spin" => {
                let mut x: u64 = 0;
                loop {
                    x = std::hint::black_box(x.wrapping_add(1));
                }
            }
            "grow" => {
                let v = vec![1u8; 256 << 20];
                Ok(v.len().to_string())
            }
            "env" => Ok(serde_json::json!({ "vars": std::env::vars().count() }).to_string()),
            "read" => std::fs::read_to_string(text(&args, "path")?).map_err(|e| e.to_string()),
            "write" => {
                std::fs::write(text(&args, "path")?, text(&args, "text")?).map_err(|e| e.to_string())?;
                Ok("\"ok\"".into())
            }
            "list" => {
                let mut names: Vec<String> = std::fs::read_dir(text(&args, "path")?)
                    .map_err(|e| e.to_string())?
                    .filter_map(|e| e.ok().map(|e| e.file_name().to_string_lossy().into_owned()))
                    .collect();
                names.sort();
                Ok(serde_json::json!(names).to_string())
            }
            "net" => match std::net::TcpStream::connect(("127.0.0.1", 9)) {
                Ok(_) => Ok("\"connected\"".into()),
                Err(e) => Err(format!("no network: {e}")),
            },
            "calls" => Ok(calls.to_string()),
            "panic" => panic!("the guest panicked on purpose"),
            other => Err(format!("no function {other}")),
        }
    }
}

export!(FnGuest);
