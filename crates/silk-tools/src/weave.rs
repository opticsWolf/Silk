// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `WeaveControlClient` (§9.6): Silk's side of Weave's control API.
//!
//! Silk does not depend on `weave-control`; it speaks the protocol that
//! crate serves (JSON-RPC 2.0, one message a line, `weave-control 1.0` and
//! its `1.1-draft` plugin methods). Three transports:
//!
//! * [`Transport::spawn`]: a child serving stdio (`weave-dev serve
//!   --headless`, `weave-control`), killed when the client drops;
//! * [`Transport::tcp`]: a running Weave's control port;
//! * [`Transport::in_memory`]: a closure, for a host that embeds Silk
//!   (`weave-gpui` passes its own dispatcher).
//!
//! Every edit an agent makes is wrapped in `history.begin` / `history.end`
//! with an "Agent: …" label, so it is one undo step a person sees as the
//! agent's and undoes like their own (D72).
//!
//! A TCP listener authenticates its handshake, so [`Transport::tcp`] resolves
//! the control token first — the explicit one, else `WEAVE_CONTROL_TOKEN`, else
//! the file `WEAVE_CONTROL_TOKEN_FILE` names — and sends it as `params.token` in
//! `weave.handshake` (A2). Those are the names Weave itself reads and no others
//! (N14): a token variable generic enough to be somebody else's credential must
//! never be sent to whatever address is configured. Without a token, Silk's
//! `weave` tool could not reach a default Weave at all.

use std::io::{BufRead, BufReader, Write};
use std::net::TcpStream;
use std::path::Path;
use std::process::{ChildStdin, ChildStdout, Stdio};
use std::sync::{Arc, Mutex};

use serde_json::{json, Value as J};

use silk_sandbox::process;

/// The revision this client was written against.
pub const REVISION: &str = "1.0";

/// A refusal from Weave (`code` set) or a broken transport (`code` None).
#[derive(Clone, Debug, PartialEq)]
pub struct ControlError {
    pub code: Option<i64>,
    pub message: String,
}

impl ControlError {
    fn transport(message: impl Into<String>) -> Self {
        ControlError { code: None, message: message.into() }
    }
    /// Weave answered, and the answer was no.
    pub fn refused(&self) -> bool {
        self.code.is_some()
    }
}

impl std::fmt::Display for ControlError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.code {
            Some(_) => write!(f, "Refused: {}", self.message),
            None => write!(f, "Weave could not be reached: {}", self.message),
        }
    }
}

type Handler = dyn Fn(&str, &J) -> Result<J, ControlError> + Send + Sync;

enum Link {
    Lines {
        reader: Box<dyn BufRead + Send>,
        writer: Box<dyn Write + Send>,
        child: Option<process::StdChild>,
        /// The control token a `weave.handshake` over this link carries, if
        /// this transport has one (a TCP listener authenticates its handshake;
        /// stdio does not).
        token: Option<String>,
        next: u64,
    },
    Memory(Box<Handler>),
}

impl Drop for Link {
    fn drop(&mut self) {
        if let Link::Lines { child: Some(c), .. } = self {
            let _ = c.start_kill();
            let _ = c.wait();
        }
    }
}

/// How the client reaches Weave.
pub struct Transport(Link);

impl Transport {
    /// A child process serving the control API on stdio.
    ///
    /// The child is started under [`silk_sandbox::process`] with
    /// `SpawnPolicy::FailClosed`, so it is in Silk's own process tree under the
    /// same job object as every other child Silk starts: a `weave-dev` that
    /// outlived a crashed Silk would hold the project's ports and its lock, and
    /// a `weave-dev` whose tree could not be established is not run at all.
    pub fn spawn(program: &Path, args: &[String]) -> Result<Transport, ControlError> {
        let what = format!("'{}'", program.display());
        let args: Vec<String> = args.to_vec();
        let program = program.to_path_buf();
        let mut child = process::spawn_std_program(
            process::SpawnPolicy::FailClosed,
            &program,
            || {
                let mut cmd = std::process::Command::new(&program);
                cmd.args(&args).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null());
                cmd
            },
            &what,
        )
        .map_err(ControlError::transport)?;
        let stdin: ChildStdin = child.stdin().ok_or_else(|| ControlError::transport("no stdin"))?;
        let stdout: ChildStdout = child.stdout().ok_or_else(|| ControlError::transport("no stdout"))?;
        Ok(Transport(Link::Lines {
            reader: Box::new(BufReader::new(stdout)),
            writer: Box::new(stdin),
            child: Some(child),
            token: None,
            next: 1,
        }))
    }

    /// A Weave listening for control connections on *addr*.
    ///
    /// The token is the one [`control_token`] resolves: an explicit one given
    /// to [`tcp_with_token`](Self::tcp_with_token), else the environment, else
    /// the token file. Without it a default Weave refuses the handshake with
    /// `-32005` and the connection is closed.
    pub fn tcp(addr: &str) -> Result<Transport, ControlError> {
        Transport::tcp_with_token(addr, None)
    }

    /// A Weave on *addr*, authenticating with *token* (and with
    /// [`control_token`]'s answer when that is `None`).
    pub fn tcp_with_token(addr: &str, token: Option<&str>) -> Result<Transport, ControlError> {
        let token = control_token(token.map(str::to_string));
        let s = TcpStream::connect(addr).map_err(|e| ControlError::transport(format!("{addr}: {e}")))?;
        let r = s.try_clone().map_err(|e| ControlError::transport(e.to_string()))?;
        Ok(Transport(Link::Lines {
            reader: Box::new(BufReader::new(r)),
            writer: Box::new(s),
            child: None,
            token,
            next: 1,
        }))
    }

    /// A host's own dispatcher: `(method, params) -> result`.
    pub fn in_memory(f: impl Fn(&str, &J) -> Result<J, ControlError> + Send + Sync + 'static) -> Transport {
        Transport(Link::Memory(Box::new(f)))
    }

    /// The control token this transport authenticates with, if it has one.
    pub fn token(&self) -> Option<&str> {
        match &self.0 {
            Link::Lines { token, .. } => token.as_deref(),
            Link::Memory(_) => None,
        }
    }

    fn call(&mut self, method: &str, params: &J) -> Result<J, ControlError> {
        let (reader, writer, next) = match &mut self.0 {
            Link::Memory(f) => return f(method, params),
            Link::Lines { reader, writer, next, .. } => (reader, writer, next),
        };
        let id = *next;
        *next += 1;
        let msg = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
        writeln!(writer, "{msg}")
            .and_then(|_| writer.flush())
            .map_err(|e| ControlError::transport(e.to_string()))?;
        loop {
            let mut line = String::new();
            let n = reader.read_line(&mut line).map_err(|e| ControlError::transport(e.to_string()))?;
            if n == 0 {
                return Err(ControlError::transport("the connection closed"));
            }
            let Ok(reply) = serde_json::from_str::<J>(line.trim()) else { continue };
            // A notification (`weave.events`) or a stale answer: not ours.
            if reply.get("id").and_then(J::as_u64) != Some(id) {
                continue;
            }
            if let Some(e) = reply.get("error") {
                return Err(ControlError {
                    code: Some(e["code"].as_i64().unwrap_or(-32000)),
                    message: e["message"].as_str().unwrap_or("refused").to_string(),
                });
            }
            return Ok(reply.get("result").cloned().unwrap_or(J::Null));
        }
    }
}

/// What the handshake said about the server.
#[derive(Clone, Debug, Default)]
pub struct ServerInfo {
    pub revision: String,
    pub drafts: Vec<String>,
    pub methods: Vec<String>,
}

/// The control token a TCP handshake authenticates with (A2, Q3).
///
/// In order: *explicit* (what a caller named), the file
/// `WEAVE_CONTROL_TOKEN_FILE` names (read and trimmed), then
/// `WEAVE_CONTROL_TOKEN` — matching Weave's own client order ("file first", so
/// a per-launch token file overrides a leftover shell token without putting a
/// secret in a child's environment). Those are Weave's own two names and
/// nothing else: a Silk-only alias such as a bare `WEAVE_TOKEN` was generic
/// enough to pick up an unrelated credential and send it to whatever address
/// was configured (N14). An empty answer is no token at all, and the handshake
/// then carries none, which a listener started with `--no-auth` still accepts.
pub fn control_token(explicit: Option<String>) -> Option<String> {
    let given = |value: String| {
        let value = value.trim().to_string();
        (!value.is_empty()).then_some(value)
    };
    if let Some(token) = explicit.and_then(given) {
        return Some(token);
    }
    if let Some(path) = std::env::var_os("WEAVE_CONTROL_TOKEN_FILE") {
        if let Ok(contents) = std::fs::read_to_string(path) {
            if let Some(token) = given(contents) {
                return Some(token);
            }
        }
    }
    std::env::var("WEAVE_CONTROL_TOKEN").ok().and_then(given)
}

/// A client of one Weave. Cheap to clone; calls are serialised.
#[derive(Clone)]
pub struct WeaveControlClient {
    link: Arc<Mutex<Transport>>,
    info: Arc<ServerInfo>,
}

impl WeaveControlClient {
    /// Connect over *transport* and shake hands as *client*.
    ///
    /// A transport with a control token sends it as `params.token` of
    /// `weave.handshake`: Weave's TCP listener authenticates that one message
    /// and answers `-32005` (and closes the connection) for anything else, so a
    /// handshake without the token is not a connection at all (A2).
    pub fn connect(mut transport: Transport, client: &str) -> Result<Self, ControlError> {
        let token = transport.token().map(str::to_string);
        let mut params = json!({"client": client, "revision": REVISION});
        if let Some(token) = token {
            params["token"] = json!(token);
        }
        let hello = transport.call("weave.handshake", &params)?;
        if hello["contract"] != "weave-control" {
            return Err(ControlError::transport(format!("not a weave-control server: {hello}")));
        }
        let strings = |k: &str| -> Vec<String> {
            hello[k]
                .as_array()
                .map(|a| a.iter().filter_map(J::as_str).map(String::from).collect())
                .unwrap_or_default()
        };
        let info = ServerInfo {
            revision: hello["revision"].as_str().unwrap_or_default().to_string(),
            drafts: strings("drafts"),
            methods: strings("methods"),
        };
        Ok(WeaveControlClient { link: Arc::new(Mutex::new(transport)), info: Arc::new(info) })
    }

    pub fn info(&self) -> &ServerInfo {
        &self.info
    }

    /// Whether the server lists *method* in its handshake.
    pub fn has(&self, method: &str) -> bool {
        self.info.methods.iter().any(|m| m == method)
    }

    /// One call, blocking.
    pub fn call_blocking(&self, method: &str, params: J) -> Result<J, ControlError> {
        let mut t = self.link.lock().unwrap_or_else(|e| e.into_inner());
        t.call(method, &params)
    }

    /// One call, off the async runtime's threads.
    pub async fn call(&self, method: &str, params: J) -> Result<J, ControlError> {
        let (me, m) = (self.clone(), method.to_string());
        tokio::task::spawn_blocking(move || me.call_blocking(&m, params))
            .await
            .map_err(|e| ControlError::transport(e.to_string()))?
    }

    /// *f*'s calls as one undo step labelled *label*. The macro is closed
    /// whatever *f* answers.
    pub fn edit_blocking<T>(
        &self,
        label: &str,
        f: impl FnOnce(&Self) -> Result<T, ControlError>,
    ) -> Result<T, ControlError> {
        self.call_blocking("history.begin", json!({"label": label}))?;
        let out = f(self);
        let closed = self.call_blocking("history.end", json!({}));
        let out = out?;
        closed?;
        Ok(out)
    }
}

/// The `weave-dev` CLI, for the node-dev tools and a headless session.
pub fn weave_dev_serve(
    weave_dev: &Path,
    roots: &[&Path],
    project: Option<&Path>,
) -> Result<Transport, ControlError> {
    let mut args = vec!["serve".to_string(), "--headless".to_string()];
    args.extend(roots.iter().map(|r| r.to_string_lossy().into_owned()));
    if let Some(p) = project {
        args.push("--project".into());
        args.push(p.to_string_lossy().into_owned());
    }
    Transport::spawn(weave_dev, &args)
}
