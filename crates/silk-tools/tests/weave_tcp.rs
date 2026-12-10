// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! A2: Silk's Weave client authenticates its TCP handshake.
//!
//! Weave's control listener authenticates the first message on a TCP
//! connection: `weave.handshake` must carry `params.token`, and anything else is
//! answered with `-32005` and closed. Silk once sent no token at all, so its
//! `weave` tool could not reach a default Weave; neither repository's CI had a
//! test that would have said so. These stand a listener up that does what
//! Weave's does, and check both halves: the token that goes out, and the clean
//! refusal that comes back for a wrong one.

use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::thread::JoinHandle;

use serde_json::{json, Value as J};
use silk_tools::weave::{Transport, WeaveControlClient};

/// The `weave.handshake` result a real listener answers with.
fn hello() -> J {
    json!({
        "contract": "weave-control",
        "revision": "1.0",
        "drafts": ["1.1-draft"],
        "methods": ["weave.handshake", "history.begin", "history.end"],
    })
}

/// A listener that accepts one connection, checks its handshake against *token*
/// the way Weave does, and reports the `params` it was sent.
fn weaver(token: &'static str) -> (String, JoinHandle<J>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a loopback port");
    let addr = listener.local_addr().expect("an address").to_string();
    let handle = std::thread::spawn(move || {
        let (stream, _) = listener.accept().expect("one connection");
        let mut reader = BufReader::new(stream.try_clone().expect("a readable stream"));
        let mut writer = stream;
        let mut line = String::new();
        reader.read_line(&mut line).expect("a whole request line");
        let request: J = serde_json::from_str(line.trim()).expect("the request is JSON");
        let params = request["params"].clone();
        let reply = if request["method"] != "weave.handshake" {
            json!({"jsonrpc": "2.0", "id": request["id"], "error": {
                "code": -32005, "message": "unauthorized: the first message must be a handshake"}})
        } else if params["token"].as_str() == Some(token) {
            json!({"jsonrpc": "2.0", "id": request["id"], "result": hello()})
        } else {
            json!({"jsonrpc": "2.0", "id": request["id"], "error": {
                "code": -32005, "message": "unauthorized: the token does not match"}})
        };
        writeln!(writer, "{reply}").expect("a reply goes out");
        writer.flush().expect("the reply is flushed");
        params
    });
    (addr, handle)
}

/// The token a transport was built with goes out as `params.token`, beside the
/// client and the revision.
#[test]
fn a_tcp_handshake_carries_its_token() {
    let (addr, seen) = weaver("s3cret-token");
    let client = WeaveControlClient::connect(
        Transport::tcp_with_token(&addr, Some("s3cret-token")).expect("a loopback client"),
        "silk",
    )
    .expect("the handshake authenticates");
    assert_eq!(client.info().revision, "1.0");
    assert_eq!(client.info().drafts, ["1.1-draft"]);
    let params = seen.join().expect("the listener finished");
    assert_eq!(params["token"], json!("s3cret-token"));
    assert_eq!(params["client"], json!("silk"));
    assert_eq!(params["revision"], json!("1.0"));
}

/// A wrong token is a refusal with Weave's own code, not a broken transport:
/// the caller can tell "Weave said no" from "Weave is not there".
#[test]
fn a_refused_token_is_a_clean_refusal() {
    let (addr, seen) = weaver("the-right-token");
    let error = WeaveControlClient::connect(
        Transport::tcp_with_token(&addr, Some("a-guess")).expect("a loopback client"),
        "silk",
    )
    .err()
    .expect("a wrong token is refused");
    assert_eq!(error.code, Some(-32005), "{error}");
    assert!(error.refused(), "{error}");
    assert_eq!(seen.join().expect("the listener finished")["token"], json!("a-guess"));
}

/// Where the token comes from when the caller names none, end to end through
/// `Transport::tcp`: no token at all (so no `params.token`), then
/// `WEAVE_CONTROL_TOKEN` when no file is named, then the file
/// `WEAVE_CONTROL_TOKEN_FILE` names — read and trimmed — when both are set. That
/// is the whole order, "explicit, then the file, then the variable", over
/// Weave's own two names and no others. One test, because the environment is
/// process-wide and a second test mutating it would race this one; the case this
/// cannot cover — a token file that is named but cannot be read, which is an
/// error rather than a fallback to the variable (R6) — is `weave.rs`'s own unit
/// test, which hands its environment in instead of leaving a broken path set
/// here for every later `Transport::tcp` in this binary.
#[test]
fn the_token_comes_from_the_environment_or_the_token_file() {
    let names = ["WEAVE_CONTROL_TOKEN", "WEAVE_CONTROL_TOKEN_FILE", "WEAVE_TOKEN"];
    let tmp = tempfile::tempdir().expect("a temporary directory");
    let file = tmp.path().join("control.token");
    std::fs::write(&file, "from-a-file\n").expect("the token file");
    for name in names {
        std::env::remove_var(name);
    }

    // Nothing named, nothing in the environment: the handshake carries no
    // token, and the listener refuses it.
    let (addr, seen) = weaver("from-a-file");
    assert!(WeaveControlClient::connect(Transport::tcp(&addr).expect("a loopback client"), "silk").is_err());
    let params = seen.join().expect("the listener finished");
    assert!(params.get("token").is_none(), "no token means no token parameter: {params}");

    // `WEAVE_TOKEN` is not one of Weave's names: it is generic enough to be
    // somebody else's credential, so Silk must not send it anywhere (N14).
    std::env::set_var("WEAVE_TOKEN", "somebody-elses-credential");
    let (addr, seen) = weaver("from-a-file");
    assert!(WeaveControlClient::connect(Transport::tcp(&addr).expect("a loopback client"), "silk").is_err());
    let params = seen.join().expect("the listener finished");
    assert!(params.get("token").is_none(), "WEAVE_TOKEN is not a Weave token: {params}");
    std::env::remove_var("WEAVE_TOKEN");

    // The variable alone works when no file is set.
    std::env::set_var("WEAVE_CONTROL_TOKEN", "from-the-environment");
    let (addr, seen) = weaver("from-the-environment");
    WeaveControlClient::connect(Transport::tcp(&addr).expect("a loopback client"), "silk")
        .expect("the environment's token authenticates");
    assert_eq!(seen.join().expect("the listener finished")["token"], json!("from-the-environment"));

    // And the token file wins over the environment variable when both are set (Q3).
    std::env::set_var("WEAVE_CONTROL_TOKEN_FILE", &file);
    let (addr, seen) = weaver("from-a-file");
    WeaveControlClient::connect(Transport::tcp(&addr).expect("a loopback client"), "silk")
        .expect("the file's token authenticates");
    assert_eq!(seen.join().expect("the listener finished")["token"], json!("from-a-file"));
    for name in names {
        std::env::remove_var(name);
    }
}
