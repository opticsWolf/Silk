// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk-weave-plugin`: Silk as a Weave service plugin (OKFGRAPH plan §8.1).
//!
//! Started by Weave from `plugin/weave-plugin.toml`'s component (`mode =
//! "service"`, `contract = "weave-node 2.0"`). It speaks weave-node 2.0 on
//! stdin/stdout — the protocol pipe is moved off fd 1 first, so nothing Silk or
//! a library prints can corrupt a frame — serves every Silk kind, detached
//! agent runs, the control channel and the `silk` RPC namespace, and on `bye`
//! or end of input shuts the Silk runtime (model pools, MCP sessions, session
//! databases, sidecars) down before it exits.
//!
//! ```text
//! silk-weave-plugin [--root <dir>]
//! ```
//!
//! `--root` (or `SILK_WEAVE_ROOT`) is Silk's state root; the default is
//! Silk's own.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

use silk_runtime::{RuntimeConfig, SilkRuntime};
use silk_weave::{protocol_out, routed_runtime, ControlChannel, Out, Service};

/// Total graceful shutdown budget (Weave waits 5 s after `bye` before kill).
#[cfg(test)]
const SHUTDOWN_BUDGET: Duration = Duration::from_millis(4500);

/// How long shutdown waits for detached runs to report `finished`.
const RELEASE_BOUND: Duration = Duration::from_secs(1);

fn runtime_config(root: Option<PathBuf>) -> RuntimeConfig {
    let mut config = match root {
        Some(root) => RuntimeConfig::at(root),
        None => RuntimeConfig::default(),
    };
    // Keep runtime.shutdown_blocking() <= 3.5 s so RELEASE_BOUND + shutdown
    // fits within SHUTDOWN_BUDGET (4.5 s total < Weave's 5 s deadline).
    config.limits.runs = Duration::from_millis(500);
    config.limits.decisions = Duration::from_millis(250);
    config.limits.mcp = Duration::from_millis(750);
    config.limits.sidecars = Duration::from_millis(1250);
    config.limits.ledgers = Duration::from_millis(750);
    config
}

fn root() -> Option<PathBuf> {
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--root" {
            return args.next().map(PathBuf::from);
        }
        if let Some(root) = arg.strip_prefix("--root=") {
            return Some(PathBuf::from(root));
        }
    }
    std::env::var_os("SILK_WEAVE_ROOT").filter(|root| !root.is_empty()).map(PathBuf::from)
}

fn main() -> ExitCode {
    // A coding agent starts this program as its stdio MCP server; it only
    // relays to the running Silk process, and must not start a runtime.
    if let Some(pos) = std::env::args().position(|arg| arg == silk_mcp::bridge::BRIDGE_FLAG) {
        let addr = match std::env::args().nth(pos + 1) {
            Some(addr) => addr,
            None => return ExitCode::FAILURE,
        };
        return if silk_mcp::bridge::run_stdio_bridge(&addr) == 0 {
            ExitCode::SUCCESS
        } else {
            ExitCode::FAILURE
        };
    }
    // First, before any thread can print: frames own the real stdout.
    let out = Out::new(protocol_out());
    let channel = ControlChannel::new(out.clone());
    let builder = SilkRuntime::builder().config(runtime_config(root()));
    let runtime = match routed_runtime(builder, &channel) {
        Ok(runtime) => runtime,
        Err(error) => {
            eprintln!("silk-weave-plugin: Silk's runtime did not start: {error}");
            return ExitCode::FAILURE;
        }
    };
    let service = Service::new(runtime.clone(), out, channel);
    let ended = service.serve(std::io::stdin());
    service.release_all(RELEASE_BOUND);
    drop(service);
    match runtime.shutdown_blocking() {
        Ok(report) => eprintln!("silk-weave-plugin: {ended:?}; {}", report.describe()),
        Err(error) => eprintln!("silk-weave-plugin: {ended:?}; shutdown refused: {error:?}"),
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shutdown_budget_fits_within_host_deadline() {
        let config = runtime_config(None);
        let runtime_budget = config.limits.runs
            + config.limits.decisions
            + config.limits.mcp
            + config.limits.sidecars
            + config.limits.ledgers;
        assert!(
            RELEASE_BOUND + runtime_budget <= SHUTDOWN_BUDGET,
            "RELEASE_BOUND ({RELEASE_BOUND:?}) + runtime ({runtime_budget:?}) > SHUTDOWN_BUDGET ({SHUTDOWN_BUDGET:?})"
        );
    }
}
