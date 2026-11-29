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

use std::io::{BufRead, BufReader, Write};
use std::net::TcpStream;
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Arc, Mutex};

use serde_json::{json, Value as J};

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
    Lines { reader: Box<dyn BufRead + Send>, writer: Box<dyn Write + Send>, child: Option<Child>, next: u64 },
    Memory(Box<Handler>),
}

impl Drop for Link {
    fn drop(&mut self) {
        if let Link::Lines { child: Some(c), .. } = self {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

/// How the client reaches Weave.
pub struct Transport(Link);

impl Transport {
    /// A child process serving the control API on stdio.
    pub fn spawn(program: &Path, args: &[String]) -> Result<Transport, ControlError> {
        let mut cmd = Command::new(program);
        cmd.args(args).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        }
        let mut child =
            cmd.spawn().map_err(|e| ControlError::transport(format!("{}: {e}", program.display())))?;
        let stdin: ChildStdin = child.stdin.take().ok_or_else(|| ControlError::transport("no stdin"))?;
        let stdout: ChildStdout = child.stdout.take().ok_or_else(|| ControlError::transport("no stdout"))?;
        Ok(Transport(Link::Lines {
            reader: Box::new(BufReader::new(stdout)),
            writer: Box::new(stdin),
            child: Some(child),
            next: 1,
        }))
    }

    /// A Weave listening for control connections on *addr*.
    pub fn tcp(addr: &str) -> Result<Transport, ControlError> {
        let s = TcpStream::connect(addr).map_err(|e| ControlError::transport(format!("{addr}: {e}")))?;
        let r = s.try_clone().map_err(|e| ControlError::transport(e.to_string()))?;
        Ok(Transport(Link::Lines {
            reader: Box::new(BufReader::new(r)),
            writer: Box::new(s),
            child: None,
            next: 1,
        }))
    }

    /// A host's own dispatcher: `(method, params) -> result`.
    pub fn in_memory(f: impl Fn(&str, &J) -> Result<J, ControlError> + Send + Sync + 'static) -> Transport {
        Transport(Link::Memory(Box::new(f)))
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

/// A client of one Weave. Cheap to clone; calls are serialised.
#[derive(Clone)]
pub struct WeaveControlClient {
    link: Arc<Mutex<Transport>>,
    info: Arc<ServerInfo>,
}

impl WeaveControlClient {
    /// Connect over *transport* and shake hands as *client*.
    pub fn connect(mut transport: Transport, client: &str) -> Result<Self, ControlError> {
        let hello = transport.call("weave.handshake", &json!({"client": client, "revision": REVISION}))?;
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
