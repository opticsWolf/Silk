// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! A stdio server as a child process Silk can kill (§8.3, §13).
//!
//! Three properties matter and none of them is optional:
//!
//! * **The environment is scrubbed.** The child gets the allow-listed part
//!   of this process's environment, minus anything credential-shaped, plus
//!   exactly the names the spec asked for ([`silk_sandbox::process`]). A
//!   server started from a graph does not inherit the user's keys by
//!   accident.
//! * **The whole tree dies with the session.** On Windows the child is put
//!   in a Job Object with `KILL_ON_JOB_CLOSE`, and its `npx`-style
//!   grandchildren go with it; on Unix it leads its own process group,
//!   which the transport kills as a whole. Closing a session therefore
//!   closes the server, even when the server is a script that forked.
//! * **Its stderr is drained and remembered, not printed.** A server that
//!   dies during `initialize` explains itself on stderr, and that line is
//!   the difference between "could not connect" and a fix. The tail is
//!   bounded: twenty lines, never a terminal.

use std::collections::VecDeque;
use std::process::Stdio;
use std::sync::{Arc, Mutex};

use rmcp::transport::TokioChildProcess;
use silk_models::secrets::SecretResolver;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::ChildStderr;

use crate::error::McpError;
use crate::spec::McpServerSpec;

/// How many stderr lines a session keeps for diagnostics.
pub const STDERR_LINES: usize = 20;

/// The last few lines a child wrote on stderr.
#[derive(Clone, Debug, Default)]
pub struct StderrTail(Arc<Mutex<VecDeque<String>>>);

impl StderrTail {
    pub fn lines(&self) -> Vec<String> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).iter().cloned().collect()
    }

    pub fn is_empty(&self) -> bool {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    /// The tail as one line, for an error message: the last line a server
    /// wrote is almost always the one that explains the failure.
    pub fn summary(&self) -> String {
        let lines = self.lines();
        match lines.last() {
            Some(last) => last.trim().to_string(),
            None => String::new(),
        }
    }

    fn push(&self, line: String) {
        let mut guard = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if guard.len() == STDERR_LINES {
            guard.pop_front();
        }
        guard.push_back(line);
    }
}

/// Start the server and read its stderr in the background.
///
/// The error a caller gets names the program, because "cannot start 'npx'"
/// is the whole diagnosis for the most common failure there is.
pub fn stdio_child(
    spec: &McpServerSpec,
    secrets: &dyn SecretResolver,
) -> Result<(TokioChildProcess, StderrTail), McpError> {
    let program = resolve_program(&spec.command);
    // `CreateProcess` cannot run a `.cmd`/`.bat` shim, and every `npx`,
    // `uvx` and `pnpm` in an MCP config is one. `cmd /c` is what a terminal
    // does with the same line; the Job Object still wraps the whole tree.
    #[cfg(windows)]
    let is_batch = program
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("cmd") || e.eq_ignore_ascii_case("bat"));
    #[cfg(windows)]
    let mut command = if is_batch {
        let mut command = tokio::process::Command::new("cmd");
        command.arg("/c").arg(&program).args(&spec.args);
        command
    } else {
        let mut command = tokio::process::Command::new(&program);
        command.args(&spec.args);
        command
    };
    #[cfg(not(windows))]
    let mut command = {
        let mut command = tokio::process::Command::new(&program);
        command.args(&spec.args);
        command
    };
    command.env_clear().envs(spec.child_env(secrets)).stdin(Stdio::piped()).stdout(Stdio::piped());
    if !spec.cwd.trim().is_empty() {
        command.current_dir(&spec.cwd);
    }
    // No console window for a server started from a GUI.
    #[cfg(windows)]
    command.creation_flags(0x0800_0000);
    // One wrapper for the whole tree on both platforms: a Job Object on
    // Windows, a process group on Unix.
    let mut wrapped = process_wrap::tokio::CommandWrap::from(command);
    #[cfg(windows)]
    wrapped.wrap(process_wrap::tokio::JobObject);
    #[cfg(unix)]
    wrapped.wrap(process_wrap::tokio::ProcessGroup::leader());

    let (transport, stderr) =
        TokioChildProcess::builder(wrapped).stderr(Stdio::piped()).spawn().map_err(|e| {
            McpError::Connect {
                server: spec.id.clone(),
                message: format!("cannot start '{}': {e}", spec.command),
            }
        })?;
    let tail = match stderr {
        Some(stderr) => drain(stderr),
        None => StderrTail::default(),
    };
    Ok((transport, tail))
}

/// The executable a command names, as a shell would find it.
///
/// `CreateProcess` only ever appends `.exe`, so a spec that says `npx` — the
/// way every MCP config file in the wild writes it — would otherwise fail on
/// Windows with "program not found" while the same line works in a
/// terminal. This walks `PATH` and `PATHEXT` the way `cmd` does. When
/// nothing matches, the name is passed through unchanged: the spawn error
/// then quotes what the person actually wrote.
pub fn resolve_program(command: &str) -> std::path::PathBuf {
    let name = command.trim();
    let path = std::path::PathBuf::from(name);
    // A path (or a bare name with an extension) is taken as written.
    if name.is_empty() || path.components().count() > 1 {
        return path;
    }
    let exts = extensions();
    let Some(search) = std::env::var_os("PATH") else { return path };
    for dir in std::env::split_paths(&search) {
        for ext in &exts {
            let candidate = dir.join(format!("{name}{ext}"));
            if candidate.is_file() {
                return candidate;
            }
        }
    }
    path
}

fn extensions() -> Vec<String> {
    #[cfg(windows)]
    {
        let raw = std::env::var("PATHEXT").unwrap_or_else(|_| ".COM;.EXE;.BAT;.CMD".to_string());
        // No bare name: a Node install ships an extensionless `npx` shell
        // script next to `npx.cmd`, and CreateProcess cannot run the first.
        raw.split(';').filter(|e| e.starts_with('.')).map(|e| e.to_lowercase()).collect()
    }
    #[cfg(not(windows))]
    {
        vec![String::new()]
    }
}

/// Read a child's stderr to the end, keeping the last few lines.
fn drain(stderr: ChildStderr) -> StderrTail {
    let tail = StderrTail::default();
    let sink = tail.clone();
    tokio::spawn(async move {
        let mut lines = BufReader::new(stderr).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            sink.push(line);
        }
    });
    tail
}

#[cfg(test)]
mod tests {
    use super::*;
    use silk_models::secrets::Secrets;

    #[test]
    fn the_tail_keeps_the_last_lines_and_names_the_last_one() {
        let tail = StderrTail::default();
        for i in 0..STDERR_LINES + 5 {
            tail.push(format!("line {i}"));
        }
        assert_eq!(tail.lines().len(), STDERR_LINES);
        assert_eq!(tail.summary(), format!("line {}", STDERR_LINES + 4));
        assert!(!tail.is_empty());
        assert_eq!(StderrTail::default().summary(), "");
    }

    #[test]
    fn a_bare_command_is_found_the_way_a_shell_finds_it() {
        // `cmd` is a shell builtin but `cmd.exe` is a file; on Windows the
        // resolution is the whole point (npx is npx.cmd). On Unix this test
        // only exercises the pass-through.
        #[cfg(windows)]
        {
            let resolved = resolve_program("cmd");
            assert!(resolved.is_file(), "{}", resolved.display());
            assert!(resolved.to_string_lossy().ends_with("cmd.exe"), "{}", resolved.display());
        }
        // A path with a separator is taken as written, found or not.
        let given = resolve_program("./not-a-real-server");
        assert_eq!(given, std::path::PathBuf::from("./not-a-real-server"));
        // A name nobody has stays itself, so the error quotes the person.
        assert_eq!(
            resolve_program("silk-mcp-no-such-program"),
            std::path::PathBuf::from("silk-mcp-no-such-program")
        );
    }

    #[test]
    fn a_program_that_does_not_exist_says_which_one() {
        let spec = McpServerSpec::stdio("ghost", "silk-mcp-no-such-program", &[]);
        let error =
            stdio_child(&spec, &Secrets::environment_only()).err().expect("a missing program is refused");
        let said = error.to_string();
        assert!(said.contains("silk-mcp-no-such-program"), "{said}");
        assert!(said.contains("ghost"), "{said}");
    }

    #[tokio::test]
    async fn a_child_gets_the_scrubbed_environment_and_its_stderr_is_drained() {
        // `cmd` on Windows, `sh` elsewhere: both echo an environment
        // variable to stderr and exit.
        #[cfg(windows)]
        let (program, args) = ("cmd", vec!["/c".to_string(), "echo %SILK_MCP_ECHO% 1>&2".to_string()]);
        #[cfg(unix)]
        let (program, args) = ("sh", vec!["-c".to_string(), "echo \"$SILK_MCP_ECHO\" 1>&2".to_string()]);
        let spec = McpServerSpec {
            env: [("SILK_MCP_ECHO".to_string(), "handed-over".to_string())].into(),
            ..McpServerSpec::stdio("echo", program, &[])
        };
        let spec = McpServerSpec { args, ..spec };
        let (_transport, tail) = stdio_child(&spec, &Secrets::environment_only()).unwrap();
        // The drain task is asynchronous: give it a moment to see EOF.
        for _ in 0..100 {
            if !tail.is_empty() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        assert_eq!(tail.summary(), "handed-over");
    }
}
