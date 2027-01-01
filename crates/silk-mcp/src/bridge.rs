// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The stdio bridge a coding agent runs as an MCP server.
//!
//! The agent starts this program as a stdio MCP server. It authenticates to the
//! local TCP listener inside the running Silk process with the per-session
//! secret it received in its environment, then only relays lines between its
//! own stdio and that connection. All tool calls run inside Silk; this process
//! never executes one.

use std::time::Duration;

use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;

/// The hidden command line flag that turns the plugin into the bridge.
pub const BRIDGE_FLAG: &str = "--mcp-bridge";
/// The environment variable that carries the session's secret to the bridge.
pub const TOKEN_ENV: &str = "SILK_MCP_BRIDGE_TOKEN";
/// The largest JSON-RPC line relayed in either direction.
pub const MAX_LINE: usize = 4 * 1024 * 1024;
/// The authentication banner the bridge sends first.
const AUTH_PREFIX: &str = "SILK-MCP/1 ";

/// Run the bridge against `addr`, then exit the process. The token is read
/// from [`TOKEN_ENV`] and is never printed or put on a command line.
pub fn run_stdio_bridge(addr: &str) -> i32 {
    let token = match std::env::var(TOKEN_ENV) {
        Ok(token) if !token.trim().is_empty() => token,
        _ => {
            eprintln!("silk mcp bridge: missing session token");
            return 1;
        }
    };
    let runtime = match tokio::runtime::Builder::new_current_thread().enable_all().build() {
        Ok(runtime) => runtime,
        Err(error) => {
            eprintln!("silk mcp bridge: cannot start: {error}");
            return 1;
        }
    };
    match runtime.block_on(relay(addr, &token)) {
        Ok(()) => 0,
        Err(error) => {
            eprintln!("silk mcp bridge: {error}");
            1
        }
    }
}

async fn relay(addr: &str, token: &str) -> Result<(), String> {
    let stream = tokio::time::timeout(Duration::from_secs(10), TcpStream::connect(addr))
        .await
        .map_err(|_| "the Silk tool server did not accept the connection".to_string())?
        .map_err(|error| format!("cannot reach the Silk tool server: {error}"))?;
    let (read_half, mut write_half) = stream.into_split();
    write_half
        .write_all(format!("{AUTH_PREFIX}{token}\n").as_bytes())
        .await
        .map_err(|error| format!("cannot authenticate: {error}"))?;
    write_half.flush().await.map_err(|error| format!("cannot authenticate: {error}"))?;

    let mut reader = BufReader::new(read_half);
    let mut answer = Vec::new();
    read_line_capped(&mut reader, &mut answer, 32)
        .await
        .map_err(|error| format!("cannot read the answer: {error}"))?;
    if answer.as_slice() != b"OK\n" {
        return Err("the Silk tool server refused the session".to_string());
    }

    // The server's read half may have buffered bytes after the banner; hand
    // them to the relay, then let it read the rest.
    let buffered = reader.buffer().to_vec();
    let server_read = BufferedRest { prefix: buffered, inner: reader.into_inner() };
    let stdin = tokio::io::stdin();
    let stdout = tokio::io::stdout();
    let to_silk = copy_lines(stdin, write_half, MAX_LINE);
    let from_silk = copy_lines(server_read, stdout, MAX_LINE);
    tokio::select! {
        result = to_silk => result.map_err(|error| format!("stdin relay failed: {error}"))?,
        result = from_silk => result.map_err(|error| format!("server relay failed: {error}"))?,
    }
    Ok(())
}

/// The bytes a BufReader read past the banner, then its socket half.
struct BufferedRest<R> {
    prefix: Vec<u8>,
    inner: R,
}

impl<R: AsyncRead + Unpin> AsyncRead for BufferedRest<R> {
    fn poll_read(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
        buf: &mut tokio::io::ReadBuf<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        if !self.prefix.is_empty() {
            let take = self.prefix.len().min(buf.remaining());
            buf.put_slice(&self.prefix[..take]);
            self.prefix.drain(..take);
            return std::task::Poll::Ready(Ok(()));
        }
        std::pin::Pin::new(&mut self.inner).poll_read(cx, buf)
    }
}

/// Relay complete newline-delimited lines, refusing a line past `max`.
async fn copy_lines<R, W>(read: R, mut write: W, max: usize) -> std::io::Result<()>
where
    R: AsyncRead + Unpin,
    W: AsyncWrite + Unpin,
{
    let mut reader = BufReader::new(read);
    let mut line = Vec::new();
    loop {
        line.clear();
        read_line_capped(&mut reader, &mut line, max).await?;
        if line.is_empty() {
            return Ok(());
        }
        write.write_all(&line).await?;
        write.flush().await?;
    }
}

/// Read one line, including its newline, and fail when it is longer than
/// `max` bytes. EOF leaves `line` empty.
async fn read_line_capped<R>(reader: &mut BufReader<R>, line: &mut Vec<u8>, max: usize) -> std::io::Result<()>
where
    R: AsyncRead + Unpin,
{
    loop {
        let available = reader.fill_buf().await?;
        if available.is_empty() {
            return Ok(());
        }
        let (take, found) = match available.iter().position(|byte| *byte == b'\n') {
            Some(index) => (index + 1, true),
            None => (available.len(), false),
        };
        if line.len() + take > max {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("a message was longer than {max} bytes"),
            ));
        }
        line.extend_from_slice(&available[..take]);
        reader.consume(take);
        if found {
            return Ok(());
        }
    }
}
