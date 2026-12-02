// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk-cli`: Silk from a terminal (SILK_RUST_PLAN §3.1, M-S5).
//!
//! ```text
//! silk-cli run --script <file> [--cwd <dir>] [--yes] [--max-rounds N] <prompt>
//! silk-cli acp --script <file> [--approval standard|none] [--max-rounds N]
//! silk-cli mcp-check --config <file> [--server <id>] [--tool <name>] [--args <json>]
//! ```
//!
//! `run` streams one run: the answer on stdout, tool calls and approvals
//! on stderr. Ctrl+C once is a soft stop, twice a force stop (§6.4.1).
//! `acp` serves the Agent Client Protocol on stdio (Zed's external agent).
//! `mcp-check` connects to a configured MCP server, lists its tools with
//! their approval floors, makes one call and prints the reach report — the
//! support tool and the M-S8 gate (§13, §20).
//!
//! Model clients arrive with silk-models (M-S6). Until then the engine is
//! a script ([`script`]): a JSON file of the answers, in order.
//!
//! Both commands that run an agent share one [`SilkRuntime`] (§4.1): the
//! terminal run and the ACP server are two front ends over the same ledger
//! registry, tool catalog and grants, and the runtime is torn down in §4.1's
//! order on the way out.

mod script;

use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use async_trait::async_trait;
use silk_acp::{AcpConfig, EngineFactory};
use silk_core::{
    AgentLoop, Answerer, ApprovalPolicy, Decision, DecisionRequest, DecisionScope, RunIds, RunInput,
    RunOutcome,
};
use silk_runtime::runs::RunSpec;
use silk_runtime::SilkRuntime;
use silk_sandbox::{FileGrant, FileGrants, Mode, Sandbox};
use silk_wire::{RunId, StreamEvent};

const USAGE: &str = "\
usage:
  silk-cli run --script <file> [--cwd <dir>] [--yes] [--max-rounds N] <prompt>
  silk-cli acp --script <file> [--approval standard|none] [--max-rounds N]
  silk-cli mcp-check --config <file> [--server <id>] [--tool <name>] [--args <json>]

--script names a JSON file of scripted answers; Silk's model clients
arrive with silk-models (M-S6).
--config for mcp-check is a file with the mcpServers shape Claude Desktop
and Cursor use; --tool and --args name the one probe call it makes.";

#[derive(Default)]
struct Opts {
    script: Option<PathBuf>,
    cwd: Option<PathBuf>,
    yes: bool,
    approval: Option<String>,
    max_rounds: Option<u32>,
    config: Option<PathBuf>,
    server: Option<String>,
    tool: Option<String>,
    args: Option<String>,
    rest: Vec<String>,
}

fn parse(args: &[String]) -> Result<Opts, String> {
    let mut o = Opts::default();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().cloned().ok_or_else(|| format!("{name} needs a value"));
        match a.as_str() {
            "--script" => o.script = Some(value("--script")?.into()),
            "--cwd" => o.cwd = Some(value("--cwd")?.into()),
            "--approval" => o.approval = Some(value("--approval")?),
            "--max-rounds" => {
                o.max_rounds =
                    Some(value("--max-rounds")?.parse().map_err(|_| "--max-rounds takes a number")?)
            }
            "--config" => o.config = Some(value("--config")?.into()),
            "--server" => o.server = Some(value("--server")?),
            "--tool" => o.tool = Some(value("--tool")?),
            "--args" => o.args = Some(value("--args")?),
            "--yes" => o.yes = true,
            s if s.starts_with("--") => return Err(format!("unknown option {s}")),
            s => o.rest.push(s.to_string()),
        }
    }
    Ok(o)
}

fn engines(o: &Opts) -> Result<Arc<dyn EngineFactory>, String> {
    let path = o.script.as_ref().ok_or("no engine: pass --script <file> (model clients arrive with M-S6)")?;
    Ok(Arc::new(script::Script::load(path)?))
}

fn approval(o: &Opts) -> Result<ApprovalPolicy, String> {
    match o.approval.as_deref() {
        None | Some("standard") => Ok(ApprovalPolicy::standard()),
        Some("none") => Ok(ApprovalPolicy::none()),
        Some(other) => Err(format!("--approval is 'standard' or 'none', not '{other}'")),
    }
}

/// Asks on the terminal; `--yes` allows everything once.
struct TerminalAnswerer {
    yes: bool,
}

#[async_trait]
impl Answerer for TerminalAnswerer {
    async fn answer(&self, r: &DecisionRequest) -> Decision {
        if self.yes {
            return Decision::AllowOnce;
        }
        let prompt = format!("Allow '{}' {}? [y]es / [r]un / [a]lways / [N]o: ", r.tool, r.args_preview);
        let line = tokio::task::spawn_blocking(move || {
            eprint!("{prompt}");
            let _ = std::io::stderr().flush();
            let mut line = String::new();
            std::io::stdin().lock().read_line(&mut line).map(|_| line)
        })
        .await;
        match line.ok().and_then(Result::ok).as_deref().map(str::trim) {
            Some("y" | "yes") => Decision::AllowOnce,
            Some("r" | "run") => Decision::AllowRun,
            Some("a" | "always") => Decision::AllowAlways,
            _ => Decision::deny("the user said no"),
        }
    }
}

async fn run(o: Opts, runtime: Arc<SilkRuntime>) -> Result<ExitCode, String> {
    let prompt = o.rest.join(" ");
    if prompt.trim().is_empty() {
        return Err("run needs a prompt".into());
    }
    let cwd = match &o.cwd {
        Some(c) => std::path::absolute(c).map_err(|e| e.to_string())?,
        None => std::env::current_dir().map_err(|e| e.to_string())?,
    };
    let grants = FileGrants {
        root: String::new(),
        roots: vec![],
        entries: vec![
            FileGrant::new(cwd.to_string_lossy(), Mode::ReadWrite),
            FileGrant::new(cwd.join(silk_acp::STATE_DIR).to_string_lossy(), Mode::Blocked),
        ],
    };
    let sandbox = Arc::new(Sandbox::with_grants(&cwd, &grants)?);
    // §9: the runtime's catalog, over this run's sandbox, with the process's
    // standing grants (D35).
    let tools = runtime.toolbox(sandbox, approval(&o)?).map_err(|e| e.to_string())?;
    let run_id = RunId::new(format!("cli-{}", DecisionScope::next_id()));
    // §4.2: one entry, so a status line sees the run and a teardown can cut it.
    // The control is the registry's: `spawn` gives it to the loop, and Ctrl+C
    // and `shutdown()` therefore stop the same run.
    let run =
        runtime.runs.start(RunSpec::new(run_id.clone()).agent("silk-cli")).map_err(|e| e.to_string())?;
    let mut lp = AgentLoop::new(engines(&o)?.engine(Vec::new())?)
        .tools(Arc::new(tools))
        .decisions(DecisionScope::new(Arc::new(TerminalAnswerer { yes: o.yes })))
        .ids(RunIds {
            run_id: run_id.clone(),
            agent: "silk-cli".into(),
            agent_id: "cli".into(),
            worker: None,
        });
    if let Some(n) = o.max_rounds {
        lp = lp.max_rounds(n);
    }

    let stopper = run.control().clone();
    tokio::spawn(async move {
        let mut presses = 0;
        while tokio::signal::ctrl_c().await.is_ok() {
            presses += 1;
            eprintln!(
                "\n[{}]",
                if presses == 1 { "stopping after this step; Ctrl+C again to cut it" } else { "cut" }
            );
            stopper.request_stop(presses > 1);
        }
    });

    let (task, mut events) = run.spawn(lp, RunInput::text(prompt));
    let mut out = std::io::stdout();
    while let Some(ev) = events.recv().await {
        match ev.event {
            StreamEvent::Delta { delta, .. } => {
                let _ = out.write_all(delta.as_bytes());
                let _ = out.flush();
            }
            StreamEvent::ToolCall { tool_name, tool_args, .. } => {
                eprintln!("\n→ {tool_name} {}", serde_json::Value::Object(tool_args));
            }
            StreamEvent::ToolResult { tool_name, error, error_message, result, .. } => {
                // A file tool reports a refusal in its body's `error`.
                let body_error = serde_json::from_str::<serde_json::Value>(&result)
                    .ok()
                    .and_then(|v| v.get("error").and_then(|e| e.as_str()).map(str::to_string));
                match (error, body_error) {
                    (true, _) => eprintln!("← {tool_name} failed: {}", error_message.unwrap_or_default()),
                    (false, Some(e)) => eprintln!("← {tool_name}: {e}"),
                    (false, None) => eprintln!("← {tool_name} ok"),
                }
            }
            StreamEvent::Error { error, recoverable: false, .. } => eprintln!("\nerror: {error}"),
            _ => {}
        }
    }
    let joined = task.wait().await;
    let (_, outcome) = joined.map_err(|e| format!("the run failed: {e}"))?;
    println!();
    Ok(match outcome {
        RunOutcome::Final { .. } | RunOutcome::SignoffParked { .. } => ExitCode::SUCCESS,
        RunOutcome::Stopped { .. } => ExitCode::from(130),
        other => {
            eprintln!("the run ended: {}", serde_json::to_string(&other).unwrap_or_default());
            ExitCode::FAILURE
        }
    })
}

/// `mcp-check`: connect, list, call one probe, print the reach report (§13).
async fn mcp_check(o: Opts) -> Result<ExitCode, String> {
    let path = o.config.as_ref().ok_or(
        "mcp-check needs --config <file>: a JSON file with the mcpServers shape Claude Desktop \
         and Cursor use.",
    )?;
    let args = match &o.args {
        Some(text) => Some(
            serde_json::from_str::<serde_json::Value>(text)
                .map_err(|e| format!("--args is not JSON ({e}). Try --args '{{\"query\": \"x\"}}'."))?,
        ),
        None => None,
    };
    let reports = silk_mcp::check::check_config(
        path,
        o.server.as_deref(),
        &silk_core::secrets::Secrets::from_home(),
        o.tool.as_deref(),
        args,
    )
    .await
    .map_err(|e| e.to_string())?;
    let mut out = std::io::stdout();
    for (index, report) in reports.iter().enumerate() {
        if index > 0 {
            let _ = out.write_all(b"\n");
        }
        let _ = writeln!(out, "{}", silk_mcp::check::render(report));
    }
    Ok(ExitCode::SUCCESS)
}

async fn acp(o: Opts, runtime: Arc<SilkRuntime>) -> Result<ExitCode, String> {
    let mut cfg = AcpConfig::new(runtime, engines(&o)?);
    cfg.approval = approval(&o)?;
    if let Some(n) = o.max_rounds {
        cfg.max_rounds = n;
    }
    silk_acp::serve(cfg, agent_client_protocol::Stdio::new()).await.map_err(|e| e.to_string())?;
    Ok(ExitCode::SUCCESS)
}

/// §4.1: the process's one runtime. `#[tokio::main]` already owns the runtime
/// this binary runs on, so it is passed in rather than built again (§4.3).
fn runtime() -> Result<Arc<SilkRuntime>, String> {
    SilkRuntime::builder()
        .handle(tokio::runtime::Handle::current())
        .build()
        .map_err(|e| format!("silk-cli: {e}"))
}

#[tokio::main]
async fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some((cmd, rest)) = args.split_first() else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    let opts = match parse(rest) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("{e}\n\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    let shared = match cmd.as_str() {
        "run" | "acp" => match runtime() {
            Ok(runtime) => Some(runtime),
            Err(e) => {
                eprintln!("{e}");
                return ExitCode::FAILURE;
            }
        },
        _ => None,
    };
    let done = match cmd.as_str() {
        "run" => run(opts, shared.clone().expect("the runtime was built")).await,
        "acp" => acp(opts, shared.clone().expect("the runtime was built")).await,
        "mcp-check" => mcp_check(opts).await,
        "-h" | "--help" | "help" => {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        other => Err(format!("unknown command '{other}'\n\n{USAGE}")),
    };
    // §4.1: the teardown runs on every exit, and says what it left behind when
    // it could not finish a step.
    if let Some(runtime) = shared {
        let report = runtime.shutdown().await;
        if !report.complete {
            eprintln!("{}", report.describe());
        }
    }
    done.unwrap_or_else(|e| {
        eprintln!("silk-cli: {e}");
        ExitCode::FAILURE
    })
}
