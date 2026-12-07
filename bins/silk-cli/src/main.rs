// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk-cli`: Silk from a terminal (SILK_RUST_PLAN §3.1, M-S5).
//!
//! ```text
//! silk-cli run  (--model <provider>:<model> | --script <file> | --config <acp.toml>) \
//!               [--base-url <url>] [--api-key-env <VAR>] [--cwd <dir>] [--yes] \
//!               [--approval standard|none] [--max-rounds N] <prompt>
//! silk-cli acp  (--model <provider>:<model> | --script <file> | --config <acp.toml>) \
//!               [--base-url <url>] [--api-key-env <VAR>] [--approval standard|none] \
//!               [--max-rounds N]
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
//! ## Where the answers come from
//!
//! `--model openai:gpt-4o` (or `anthropic:…`, `gemini:…`, `ollama:qwen3:8b`,
//! `custom:<model>` with `--base-url`) runs on a live client from this
//! process's [`SilkRuntime`] — [`live`] explains the plumbing. `--config
//! <acp.toml>`, or `~/.weave/silk/acp.toml` when nothing else names a model,
//! is the same thing written down: a `[model]` table (provider, model, an
//! optional `base_url`, `api_key_env`, `temperature`, `max_tokens`,
//! `system_prompt`) and an optional `[agent]` table (`approval`,
//! `max_rounds`, `cwd`). A flag wins over the file it also appears in.
//!
//! `--script <file>` is still the scripted engine ([`script`]): a JSON file
//! of the answers, in order, so a test can drive both commands with no
//! socket and no key. `--script` and `--model` say two different things and
//! are refused together.
//!
//! Both commands that run an agent share one [`SilkRuntime`] (§4.1): the
//! terminal run and the ACP server are two front ends over the same ledger
//! registry, tool catalog and grants, and the runtime is torn down in §4.1's
//! order on the way out.

mod live;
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
  silk-cli run  (--model <provider>:<model> | --script <file> | --config <acp.toml>) \
[--base-url <url>] [--api-key-env <VAR>] [--cwd <dir>] [--yes] \
[--approval standard|none] [--max-rounds N] <prompt>
  silk-cli acp  (--model <provider>:<model> | --script <file> | --config <acp.toml>) \
[--base-url <url>] [--api-key-env <VAR>] [--approval standard|none] [--max-rounds N]
  silk-cli mcp-check --config <file> [--server <id>] [--tool <name>] [--args <json>]

--model names the model to run on: <provider>:<model>, where the provider is
openai, anthropic, gemini, ollama, custom, or any other preset with a URL
(openrouter, lmstudio, llamacpp, vllm, litellm, opencode, opencode-go).
The key is read from the provider's environment variable, or from the one
--api-key-env names, or from ~/.weave/silk/secrets.json (D22: the name, never
the value). --base-url points a --model at another OpenAI-compatible server.

--config for run and acp is an acp.toml: a [model] table (provider, model,
base_url, api_key_env, temperature, max_tokens, system_prompt) and an
optional [agent] table (approval, max_rounds, cwd). With neither --model nor
--script, --config is read, else ~/.weave/silk/acp.toml.

--script names a JSON file of scripted answers, for a test with no socket.
It cannot be combined with --model.

--config for mcp-check is a file with the mcpServers shape Claude Desktop
and Cursor use; --tool and --args name the one probe call it makes.";

#[derive(Default)]
struct Opts {
    script: Option<PathBuf>,
    model: Option<String>,
    base_url: Option<String>,
    api_key_env: Option<String>,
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
            "--model" => o.model = Some(value("--model")?),
            "--base-url" => o.base_url = Some(value("--base-url")?),
            "--api-key-env" => o.api_key_env = Some(value("--api-key-env")?),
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

/// Where one `run` or `acp` gets its engines and its agent settings: a
/// script, a `--model`, or an `acp.toml`.
struct Choice {
    factory: Arc<dyn EngineFactory>,
    /// The `[agent]` table of the config file that was read, if one was.
    agent: live::Agent,
}

/// The one place the three sources are ordered (§20).
///
/// * `--script` and `--model` are exclusive: they name different engines.
/// * `--model` with `--base-url`/`--api-key-env` is explicit, and beats a
///   config file's `[model]`; the file's `[agent]` still applies.
/// * With neither, `--config` is read, else `~/.weave/silk/acp.toml`.
fn choose(o: &Opts, runtime: &Arc<SilkRuntime>) -> Result<Choice, String> {
    choose_at(o, runtime, live::home())
}

/// [`choose`](choose), with the `~/.weave/silk/acp.toml` fallback named
/// rather than looked up: a test can then say what the machine has.
fn choose_at(o: &Opts, runtime: &Arc<SilkRuntime>, home: Option<PathBuf>) -> Result<Choice, String> {
    if o.script.is_some() && o.model.is_some() {
        return Err("--script and --model name two different engines: pass one of them".into());
    }
    if let Some(path) = &o.script {
        return Ok(Choice { factory: Arc::new(script::Script::load(path)?), agent: live::Agent::default() });
    }
    let config = match &o.config {
        Some(path) => Some(live::File::load(path)?),
        None if o.model.is_none() => home.map(|path| live::File::load(&path)).transpose()?,
        None => None,
    };
    let agent = config.as_ref().map(|file| file.agent.clone()).unwrap_or_default();
    if let Some(spec) = &o.model {
        let model = live::Model::from_spec(spec, o.base_url.clone(), o.api_key_env.clone())?;
        return Ok(Choice { factory: Arc::new(live::Live::new(runtime.clone(), model)?), agent });
    }
    let Some(file) = config else {
        return Err(format!(
            "no engine: pass --model <provider>:<model>, --script <file>, or write {}",
            home_hint()
        ));
    };
    // A base URL or key on the command line refines the file's model, because
    // a proxy URL is the thing most often changed between two runs.
    let mut model = file.model()?;
    if let Some(url) = &o.base_url {
        model.base_url = Some(url.clone());
    }
    if let Some(name) = &o.api_key_env {
        model.api_key_env = Some(name.clone());
    }
    Ok(Choice { factory: Arc::new(live::Live::new(runtime.clone(), model)?), agent })
}

/// `~/.weave/silk/acp.toml` as a message names it.
fn home_hint() -> String {
    silk_runtime::RuntimeConfig::default().root.join(live::CONFIG_FILE).display().to_string()
}

/// `--approval`, else the file's `[agent].approval`, else `standard`.
fn approval(o: &Opts, agent: &live::Agent) -> Result<ApprovalPolicy, String> {
    match o.approval.as_deref().or(agent.approval.as_deref()) {
        None | Some("standard") => Ok(ApprovalPolicy::standard()),
        Some("none") => Ok(ApprovalPolicy::none()),
        Some(other) => Err(format!("--approval is 'standard' or 'none', not '{other}'")),
    }
}

/// `--max-rounds`, else the file's `[agent].max_rounds`.
fn max_rounds(o: &Opts, agent: &live::Agent) -> Option<u32> {
    o.max_rounds.or(agent.max_rounds)
}

/// `--cwd`, else the file's `[agent].cwd`, else the process's directory.
fn workdir(o: &Opts, agent: &live::Agent) -> Option<PathBuf> {
    o.cwd.clone().or_else(|| agent.cwd.clone())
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
    let choice = choose(&o, &runtime)?;
    let cwd = match workdir(&o, &choice.agent) {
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
    let tools = runtime.toolbox(sandbox, approval(&o, &choice.agent)?).map_err(|e| e.to_string())?;
    let run_id = RunId::new(format!("cli-{}", DecisionScope::next_id()));
    // §4.2: one entry, so a status line sees the run and a teardown can cut it.
    // The control is the registry's: `spawn` gives it to the loop, and Ctrl+C
    // and `shutdown()` therefore stop the same run.
    let run =
        runtime.runs.start(RunSpec::new(run_id.clone()).agent("silk-cli")).map_err(|e| e.to_string())?;
    let mut lp = AgentLoop::new(choice.factory.engine(Vec::new())?)
        .tools(Arc::new(tools))
        .decisions(DecisionScope::new(Arc::new(TerminalAnswerer { yes: o.yes })))
        .ids(RunIds {
            run_id: run_id.clone(),
            agent: "silk-cli".into(),
            agent_id: "cli".into(),
            worker: None,
        });
    if let Some(n) = max_rounds(&o, &choice.agent) {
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
    let choice = choose(&o, &runtime)?;
    let mut cfg = AcpConfig::new(runtime, choice.factory);
    cfg.approval = approval(&o, &choice.agent)?;
    if let Some(n) = max_rounds(&o, &choice.agent) {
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

#[cfg(test)]
mod tests {
    use super::*;
    use silk_core::toolbox::Floor;
    use std::path::Path;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    fn opts(list: &[&str]) -> Opts {
        parse(&args(list)).expect("the flags parse")
    }

    /// The message of a refusal, whichever `Result` it came out of.
    fn message<T>(result: Result<T, String>) -> String {
        match result {
            Ok(_) => panic!("this was meant to be refused"),
            Err(error) => error,
        }
    }

    /// A runtime over a temporary root that owns its own tokio runtime: the
    /// `choose` tests ask it for nothing but a client cache.
    fn runtime(root: &Path) -> Arc<SilkRuntime> {
        SilkRuntime::builder()
            .root(root)
            .secrets(Arc::new(silk_core::secrets::Secrets::environment_only()))
            .build()
            .expect("a Silk runtime")
    }

    fn acp_toml(dir: &Path, body: &str) -> PathBuf {
        let path = dir.join("acp.toml");
        std::fs::write(&path, body).expect("the config file");
        path
    }

    #[test]
    fn the_live_model_flags_are_read() {
        let o = opts(&[
            "--model",
            "openai:gpt-4o",
            "--base-url",
            "http://127.0.0.1:1234/v1",
            "--api-key-env",
            "MY_KEY",
            "--cwd",
            "work",
            "--yes",
            "write",
            "a note",
        ]);
        assert_eq!(o.model.as_deref(), Some("openai:gpt-4o"));
        assert_eq!(o.base_url.as_deref(), Some("http://127.0.0.1:1234/v1"));
        assert_eq!(o.api_key_env.as_deref(), Some("MY_KEY"));
        assert_eq!(o.cwd, Some(PathBuf::from("work")));
        assert!(o.yes);
        assert!(o.script.is_none());
        assert_eq!(o.rest, ["write", "a note"], "the prompt is what is left");
    }

    #[test]
    fn the_script_and_config_flags_are_read() {
        let o = opts(&["--script", "answers.json", "--config", "acp.toml", "--approval", "none"]);
        assert_eq!(o.script, Some(PathBuf::from("answers.json")));
        assert_eq!(o.config, Some(PathBuf::from("acp.toml")));
        assert_eq!(o.approval.as_deref(), Some("none"));
    }

    #[test]
    fn a_flag_without_a_value_names_the_flag() {
        assert_eq!(message(parse(&args(&["--model"]))), "--model needs a value");
        assert_eq!(message(parse(&args(&["--base-url"]))), "--base-url needs a value");
        assert_eq!(message(parse(&args(&["--api-key-env"]))), "--api-key-env needs a value");
        assert_eq!(message(parse(&args(&["--config"]))), "--config needs a value");
    }

    #[test]
    fn an_unknown_option_is_refused_rather_than_taken_as_prompt_text() {
        let error = message(parse(&args(&["--temprature", "0.2", "hi"])));
        assert_eq!(error, "unknown option --temprature");
    }

    #[test]
    fn max_rounds_takes_a_number() {
        assert_eq!(parse(&args(&["--max-rounds", "12"])).unwrap().max_rounds, Some(12));
        assert_eq!(message(parse(&args(&["--max-rounds", "many"]))), "--max-rounds takes a number");
    }

    #[test]
    fn a_script_and_a_model_are_two_engines_and_one_at_a_time() {
        let tmp = tempfile::tempdir().unwrap();
        let rt = runtime(tmp.path());
        let script = tmp.path().join("answers.json");
        std::fs::write(&script, "[]").unwrap();
        let o = opts(&["--script", script.to_str().unwrap(), "--model", "openai:gpt-4o"]);
        let error = message(choose_at(&o, &rt, None));
        assert!(error.contains("--script and --model"), "{error}");
    }

    #[test]
    fn no_engine_names_the_three_ways_to_name_one() {
        let tmp = tempfile::tempdir().unwrap();
        let rt = runtime(tmp.path());
        let error = message(choose_at(&opts(&["hi"]), &rt, None));
        assert!(error.contains("--model <provider>:<model>"), "{error}");
        assert!(error.contains("--script <file>"), "{error}");
        assert!(error.contains("acp.toml"), "the default file is named: {error}");
    }

    #[test]
    fn the_default_acp_toml_is_read_when_nothing_else_names_a_model() {
        let tmp = tempfile::tempdir().unwrap();
        let rt = runtime(tmp.path());
        let path = acp_toml(
            tmp.path(),
            "[model]\nprovider = \"custom\"\nmodel = \"m\"\nbase_url = \"http://127.0.0.1:9/v1\"\n\
system_prompt = \"Be brief.\"\n",
        );
        let choice = choose_at(&opts(&["--yes", "hi"]), &rt, Some(path)).unwrap();
        let engine = choice.factory.engine(Vec::new()).unwrap();
        assert_eq!(engine.system_prompt().as_deref(), Some("Be brief."));
        assert!(engine.native_tools(), "an endpoint speaks tools natively");
    }

    #[test]
    fn a_model_flag_beats_the_config_files_model() {
        let tmp = tempfile::tempdir().unwrap();
        let rt = runtime(tmp.path());
        let path = acp_toml(
            tmp.path(),
            "[model]\nprovider = \"custom\"\nmodel = \"from-file\"\n\
base_url = \"http://127.0.0.1:9/v1\"\nsystem_prompt = \"From the file.\"\n",
        );
        let o = opts(&[
            "--config",
            path.to_str().unwrap(),
            "--model",
            "custom:from-the-flag",
            "--base-url",
            "http://127.0.0.1:9/v1",
        ]);
        let choice = choose_at(&o, &rt, None).unwrap();
        let engine = choice.factory.engine(Vec::new()).unwrap();
        assert_eq!(engine.system_prompt(), None, "the flag names no system prompt");
    }

    #[test]
    fn a_config_file_is_the_agents_defaults_and_a_flag_overrides_them() {
        let tmp = tempfile::tempdir().unwrap();
        let path = acp_toml(
            tmp.path(),
            "[model]\nprovider = \"custom\"\nmodel = \"m\"\nbase_url = \"http://127.0.0.1:9/v1\"\n\
\n[agent]\napproval = \"none\"\nmax_rounds = 7\ncwd = \"somewhere\"\n",
        );
        let file = live::File::load(&path).unwrap();
        let agent = file.agent.clone();

        let bare = opts(&["hi"]);
        let policy = approval(&bare, &agent).unwrap();
        assert!(policy.ask.is_empty(), "the file's approval = none");
        assert_eq!(max_rounds(&bare, &agent), Some(7));
        assert_eq!(workdir(&bare, &agent), Some(PathBuf::from("somewhere")));

        let flagged = opts(&["--approval", "standard", "--max-rounds", "3", "--cwd", "here", "hi"]);
        let policy = approval(&flagged, &agent).unwrap();
        assert_eq!(policy.ask.len(), 3, "the flag's standard policy");
        assert!(policy.ask.contains(&Floor::Mutating));
        assert_eq!(max_rounds(&flagged, &agent), Some(3));
        assert_eq!(workdir(&flagged, &agent), Some(PathBuf::from("here")));
    }

    #[test]
    fn a_bad_approval_word_is_refused() {
        let agent = live::Agent { approval: Some("ask".into()), ..Default::default() };
        let error = message(approval(&opts(&["hi"]), &agent));
        assert!(error.contains("'ask'"), "{error}");
    }
}
