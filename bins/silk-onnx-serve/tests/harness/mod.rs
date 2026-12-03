//! Test harness: spawn the real binary, read its `{url, pid}` line, talk HTTP.
//!
//! Same shape a manager uses (`OnnxSidecarManager`): the process prints one
//! JSON line on stdout with the bound URL and its pid, and nothing else on
//! stdout. The client is hand-rolled on `std::net` so the tests bring no HTTP
//! dependency into the workspace's lock file.

#![allow(dead_code)]

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::{Duration, Instant};

/// A running `silk-onnx-serve`.
pub struct Host {
    child: Child,
    pub url: String,
    pub pid: u32,
    stdout: Receiver<String>,
    /// The write end of the host's stdin, when it was started with
    /// `--token-stdin`: the manager keeps it open for the host's whole life,
    /// and so must the harness, because EOF on it is how the host is told its
    /// parent is gone (H2).
    stdin: Option<std::process::ChildStdin>,
}

/// One HTTP answer.
pub struct Answer {
    pub status: u16,
    pub body: String,
}

impl Answer {
    pub fn json(&self) -> serde_json::Value {
        serde_json::from_str(&self.body)
            .unwrap_or_else(|err| panic!("answer is not JSON ({err}): {}\n{}", self.status, self.body))
    }
}

impl Host {
    /// Start the binary with *args*, waiting for its announcement line.
    pub fn start(args: &[&str]) -> Host {
        Host::spawn(args, &[], None)
    }

    /// Start it with extra environment (`SILK_ONNX_TOKEN`, `HF_HUB_OFFLINE`, …).
    pub fn start_with(args: &[&str], env: &[(&str, &str)]) -> Host {
        Host::spawn(args, env, None)
    }

    /// Start it with one line on stdin, for `--token-stdin`.
    pub fn start_with_stdin(args: &[&str], token: &str) -> Host {
        Host::spawn(args, &[], Some(token))
    }

    fn spawn(args: &[&str], env: &[(&str, &str)], stdin_line: Option<&str>) -> Host {
        let mut command = Command::new(env!("CARGO_BIN_EXE_silk-onnx-serve"));
        command.args(args).env("RUST_BACKTRACE", "1").stdout(Stdio::piped()).stderr(Stdio::piped());
        for (key, value) in env {
            command.env(key, value);
        }
        if stdin_line.is_some() {
            command.stdin(Stdio::piped());
        } else {
            command.stdin(Stdio::null());
        }
        let mut child = command.spawn().expect("cannot start silk-onnx-serve");
        let stdin = if let Some(line) = stdin_line {
            let mut stdin = child.stdin.take().expect("no stdin pipe");
            // The token line, and the pipe stays open: EOF is the stop signal.
            stdin.write_all(format!("{line}\n").as_bytes()).expect("cannot write the token line");
            stdin.flush().expect("cannot flush the token line");
            Some(stdin)
        } else {
            None
        };
        let stdout = child.stdout.take().expect("no stdout pipe");
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            loop {
                let mut line = String::new();
                match reader.read_line(&mut line) {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {
                        if tx.send(line).is_err() {
                            break;
                        }
                    }
                }
            }
        });
        let line =
            rx.recv_timeout(Duration::from_secs(60)).expect("silk-onnx-serve printed no announcement line");
        let announcement: serde_json::Value = serde_json::from_str(line.trim())
            .unwrap_or_else(|err| panic!("announcement is not JSON ({err}): {line}"));
        let url = announcement["url"]
            .as_str()
            .unwrap_or_else(|| panic!("announcement has no url: {line}"))
            .to_string();
        let pid =
            announcement["pid"].as_u64().unwrap_or_else(|| panic!("announcement has no pid: {line}")) as u32;
        let host = Host { child, url, pid, stdout: rx, stdin };
        host.wait_ready();
        host
    }

    /// Poll `/health` until the router answers (binding already succeeded, so
    /// this is a handful of milliseconds).
    fn wait_ready(&self) {
        let deadline = Instant::now() + Duration::from_secs(30);
        while Instant::now() < deadline {
            if let Ok(answer) = self.try_get("/health") {
                if answer.status == 200 {
                    return;
                }
            }
            thread::sleep(Duration::from_millis(20));
        }
        panic!("{} did not answer /health within 30s", self.url);
    }

    pub fn address(&self) -> String {
        self.url.trim_start_matches("http://").trim_end_matches('/').to_string()
    }

    pub fn get(&self, path: &str) -> Answer {
        self.request("GET", path, None)
    }

    fn try_get(&self, path: &str) -> std::io::Result<Answer> {
        let mut stream = TcpStream::connect(self.address())?;
        stream.set_read_timeout(Some(Duration::from_secs(30)))?;
        let request = format!("GET {path} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n", self.address());
        stream.write_all(request.as_bytes())?;
        read_answer(&mut stream)
    }

    pub fn post(&self, path: &str, body: &str) -> Answer {
        self.request("POST", path, Some(body))
    }

    /// A POST carrying `Authorization: Bearer <token>` (the admin routes).
    pub fn post_with_token(&self, path: &str, body: &str, token: &str) -> Answer {
        self.request_as(&self.address(), "POST", path, Some(body), Some(token))
    }

    /// A POST that names another `Host` (the DNS-rebinding shape).
    pub fn post_as(&self, host: &str, path: &str, body: &str) -> Answer {
        self.request_as(host, "POST", path, Some(body), None)
    }

    fn request(&self, method: &str, path: &str, body: Option<&str>) -> Answer {
        self.request_as(&self.address(), method, path, body, None)
    }

    fn request_as(
        &self,
        host: &str,
        method: &str,
        path: &str,
        body: Option<&str>,
        token: Option<&str>,
    ) -> Answer {
        let mut stream = TcpStream::connect(self.address())
            .unwrap_or_else(|err| panic!("cannot reach {}: {err}", self.url));
        stream.set_read_timeout(Some(Duration::from_secs(600))).unwrap();
        let body = body.unwrap_or("");
        let mut request = format!(
            "{method} {path} HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\n\
             Content-Length: {}\r\nConnection: close\r\n",
            body.len()
        );
        if let Some(token) = token {
            request.push_str(&format!("Authorization: Bearer {token}\r\n"));
        }
        request.push_str("\r\n");
        request.push_str(body);
        stream.write_all(request.as_bytes()).unwrap();
        read_answer(&mut stream).unwrap_or_else(|err| panic!("{method} {path} failed: {err}"))
    }

    /// Wait for the process to exit on its own (the Ctrl+C path).
    pub fn wait_exit(&mut self, timeout: Duration) -> Option<std::process::ExitStatus> {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            match self.child.try_wait() {
                Ok(Some(status)) => return Some(status),
                Ok(None) => thread::sleep(Duration::from_millis(20)),
                Err(_) => return None,
            }
        }
        None
    }

    /// Anything else the process printed on stdout after the announcement.
    pub fn extra_stdout(&self) -> Vec<String> {
        let mut lines = Vec::new();
        while let Ok(line) = self.stdout.try_recv() {
            if !line.trim().is_empty() {
                lines.push(line);
            }
        }
        lines
    }
}

impl Drop for Host {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn read_answer(stream: &mut TcpStream) -> std::io::Result<Answer> {
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw)?;
    let split = raw
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .ok_or_else(|| std::io::Error::other("no header terminator"))?;
    let head = String::from_utf8_lossy(&raw[..split]).into_owned();
    let body = &raw[split + 4..];
    let mut lines = head.lines();
    let status = lines
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse().ok())
        .ok_or_else(|| std::io::Error::other(format!("bad status line in {head}")))?;
    let chunked = lines.any(|line| {
        let lower = line.to_ascii_lowercase();
        lower.starts_with("transfer-encoding:") && lower.contains("chunked")
    });
    let text = if chunked { dechunk(body) } else { String::from_utf8_lossy(body).into_owned() };
    Ok(Answer { status, body: text })
}

/// Decode a chunked body (axum streams the NDJSON answer that way).
fn dechunk(mut raw: &[u8]) -> String {
    let mut out = Vec::new();
    while let Some(end) = raw.windows(2).position(|window| window == b"\r\n") {
        let size_line = String::from_utf8_lossy(&raw[..end]).into_owned();
        let size_text = size_line.split(';').next().unwrap_or("").trim().to_string();
        let Ok(size) = usize::from_str_radix(&size_text, 16) else {
            break;
        };
        raw = &raw[end + 2..];
        if size == 0 {
            break;
        }
        let take = size.min(raw.len());
        out.extend_from_slice(&raw[..take]);
        raw = &raw[take..];
        if raw.starts_with(b"\r\n") {
            raw = &raw[2..];
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// A path under `tests/fixtures/`.
pub fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests").join("fixtures").join(name)
}

/// Is the Hugging Face cache reachable? Live tests assume the models are there
/// (or downloadable) and say so when they are not.
pub fn model_available(model_id: &str) -> bool {
    let home = std::env::var_os("HF_HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .or_else(|| std::env::var_os("HOME"));
    let Some(home) = home else { return true };
    let stem = format!("models--{}", model_id.replace('/', "--"));
    let dir = PathBuf::from(home).join(".cache").join("huggingface").join("hub");
    dir.join(&stem).is_dir() || std::env::var("HF_HUB_OFFLINE").is_err()
}
