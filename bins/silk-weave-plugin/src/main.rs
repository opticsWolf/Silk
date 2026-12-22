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

use silk_runtime::SilkRuntime;
use silk_weave::{protocol_out, routed_runtime, ControlChannel, Out, Service};

/// How long shutdown waits for detached runs to report `finished`.
const RELEASE_BOUND: Duration = Duration::from_secs(2);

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
    // First, before any thread can print: frames own the real stdout.
    let out = Out::new(protocol_out());
    let channel = ControlChannel::new(out.clone());
    let mut builder = SilkRuntime::builder();
    if let Some(root) = root() {
        builder = builder.root(root);
    }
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
