//! `silk-onnx-serve`: embroider's ONNX models and bobine's converter behind one
//! HTTP host (SILK_RUST_PLAN §11.2, milestone M-S7).
//!
//! It is the only process in the stack that links ONNX Runtime, so a second
//! runtime never sits beside a GPU driver in `weave-gpui.exe`. It speaks the
//! wire okfgraph's `docs/external-api.md` describes (lane B), so a graph can
//! pin the vectors a host serves as strictly as one it runs itself, and the
//! shapes `python -m embroider.serve` and `python -m bobine.serve` answer, so
//! Silk's Python side has a drop-in replacement.
//!
//! ```text
//! silk-onnx-serve --listen 127.0.0.1:0 --model google/embeddinggemma-2 --dim 512
//! # stdout, one line: {"url":"http://127.0.0.1:52341","pid":12345}
//! ```
//!
//! Models open lazily on first use, one ONNX session per `(model, revision,
//! precision, max_length)` shared by every width (`/views/{handle_id}/…`), and
//! stay warm until `--idle` expires or `/admin/unload` says otherwise; Silk's
//! `OnnxSidecarManager` reads the `{url, pid}` line and owns the refcounts.
//!
//! The admin routes take a bearer token when one is configured
//! (`--token-stdin`, or `SILK_ONNX_TOKEN`); the model wire stays open on
//! loopback so `okf serve` attaches with a plain `endpoint_url`.
//!
//! **`--token-stdin` is also the parent's liveness channel.** The manager
//! writes the token line and then keeps the write end of that pipe open for
//! this process's whole life, so end-of-file on stdin means the parent closed
//! it — a clean stop, or a crash — and this host stops itself. That is the one
//! answer that behaves the same on Windows, Linux and macOS; `PR_SET_PDEATHSIG`
//! does not (on Linux it follows the OS thread that spawned the child, not the
//! process that owns it).

mod convert;
mod identity;
mod models;
mod routes;
mod systemone;
mod vision;

use std::io::BufRead;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use embroider::{DeviceReq, Precision};
use serde_json::json;

/// Usage text, printed by `--help`.
const USAGE: &str = "\
silk-onnx-serve — ONNX Runtime sidecar: embroider models + bobine converter

USAGE:
    silk-onnx-serve [OPTIONS]

OPTIONS:
    --listen <ADDR>        Address to bind (default 127.0.0.1:0; port 0 picks a
                           free port and the bound URL is printed on stdout)
    --host <HOST>          Overrides the host part of --listen
    --port <PORT>          Overrides the port part of --listen
    --model <ID>           A model this host serves (repeatable). Registry ids
                           only; the kind comes from embroider's registry.
    --device <WORD>        auto (default), cpu or cuda
    --precision <WORD>     auto (default), fp32, fp16, int8 or q8
    --cache-dir <DIR>      Hugging Face hub cache (alias: --models-dir)
    --revision <REV>       Branch, tag or sha to open the models at
    --dim <N>              Embed/vision width (0 = the model's native width)
    --max-length <N>       Token ceiling (the model's own by default)
    --idle <SECS>          Unload a view (and close an idle converter) after
                           this long unused (default 600, 0 keeps everything
                           until the process stops). Views opened by /admin/load
                           stay until /admin/unload.
    --token-stdin          Read the admin bearer token from one line on stdin
                           (else SILK_ONNX_TOKEN; without either, the admin
                           routes are loopback-only and unauthenticated)
    -h, --help             This text
    -V, --version          The version, with the embroider it was built against

ROUTES:
    GET  /health                  ok, engine, device, providers, views, pins
    GET  /v1/models               embroider identities (what okfgraph pins)
    POST /v1/embeddings           OpenAI embeddings shape
    POST /v1/images/embeddings    the vision slot, same space as its text partner
    POST /v1/rerank               Cohere/Jina shape (top_n honoured)
    POST /v1/systemone            embroider decide / decide-laya / decide-2b
    POST /tokenize                {tokens, count} from the model's tokenizer
    POST /v1/convert              bobine: PDF/DOCX/PPTX/XLSX/HTML -> Markdown (NDJSON)
    GET  /views/{handle_id}/v1/models      that view's own identity row, only
    POST /views/{handle_id}/v1/embeddings  the same wire, pinned to one view
    POST /views/{handle_id}/v1/{images/embeddings,rerank,systemone}
    POST /views/{handle_id}/tokenize
    POST /admin/load              load (or pin) a model, answer its handle
    POST /admin/unload            drop one pin (the last closes the session)
    POST /admin/shutdown          graceful stop
";

fn main() -> ExitCode {
    let options = match Options::parse(std::env::args().skip(1)) {
        Ok(Some(options)) => options,
        Ok(None) => return ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("silk-onnx-serve: {message}");
            return ExitCode::from(2);
        }
    };
    // Before the runtime and before anything is served: a host that cannot read
    // its token must not come up without it.
    let token = match startup_token(&options) {
        Ok(token) => token,
        Err(message) => {
            eprintln!("silk-onnx-serve: {message}");
            return ExitCode::from(2);
        }
    };
    let runtime = match tokio::runtime::Builder::new_multi_thread().enable_all().build() {
        Ok(runtime) => runtime,
        Err(err) => {
            eprintln!("silk-onnx-serve: cannot start the async runtime: {err}");
            return ExitCode::from(3);
        }
    };
    match runtime.block_on(serve(options, token)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("silk-onnx-serve: {message}");
            ExitCode::from(3)
        }
    }
}

/// The admin bearer token: `--token-stdin` first, then `SILK_ONNX_TOKEN`.
///
/// It is never printed, logged or published: `/health` says only whether one
/// guards the admin routes. An empty line or an empty variable is not a token.
fn startup_token(options: &Options) -> Result<Option<Arc<str>>, String> {
    if options.token_stdin {
        return read_token_stdin().map(|token| Some(Arc::<str>::from(token)));
    }
    let token = std::env::var("SILK_ONNX_TOKEN").ok().map(|token| token.trim().to_string());
    Ok(token.filter(|token| !token.is_empty()).map(Arc::<str>::from))
}

/// One line from stdin, trimmed. A manager hands it the token it generated so
/// the secret never reaches a command line (where every process can read it).
fn read_token_stdin() -> Result<String, String> {
    let mut line = String::new();
    let read = std::io::stdin().lock().read_line(&mut line).map_err(|err| format!("--token-stdin: {err}"))?;
    if read == 0 {
        return Err("--token-stdin: stdin closed before a token line".to_string());
    }
    let token = line.trim().to_string();
    if token.is_empty() {
        return Err("--token-stdin: the token line is empty".to_string());
    }
    Ok(token)
}

/// One parsed command line.
struct Options {
    listen: SocketAddr,
    device: DeviceReq,
    precision: Precision,
    cache_dir: Option<PathBuf>,
    revision: Option<String>,
    dim: usize,
    max_length: Option<usize>,
    idle: Duration,
    models: Vec<String>,
    token_stdin: bool,
}

impl Options {
    fn parse(args: impl Iterator<Item = String>) -> Result<Option<Self>, String> {
        let mut port: Option<u16> = None;
        let mut listen: Option<SocketAddr> = None;
        let mut host: Option<String> = None;
        let mut device = DeviceReq::Auto;
        let mut precision = Precision::Auto;
        let mut cache_dir = None;
        let mut revision = None;
        let mut dim = 0usize;
        let mut max_length = None;
        let mut idle = 600u64;
        let mut models = Vec::new();
        let mut token_stdin = false;

        let mut args = args.peekable();
        while let Some(flag) = args.next() {
            let mut value = |flag: &str| -> Result<String, String> {
                args.next().ok_or_else(|| format!("{flag} needs a value (see --help)"))
            };
            match flag.as_str() {
                "-h" | "--help" => {
                    print!("{USAGE}");
                    return Ok(None);
                }
                "-V" | "--version" => {
                    // The manager greps both halves before it spawns this host:
                    // the crate it expects, and the embroider the vectors (and
                    // so every `space` a graph pinned) come from.
                    println!(
                        "silk-onnx-serve {} (embroider {})",
                        env!("CARGO_PKG_VERSION"),
                        identity::ENGINE_VERSION
                    );
                    return Ok(None);
                }
                "--token-stdin" => token_stdin = true,
                "--listen" => {
                    let raw = value("--listen")?;
                    listen = Some(raw.parse().map_err(|err| format!("--listen {raw}: {err}"))?);
                }
                "--host" => host = Some(value("--host")?),
                "--port" => {
                    let raw = value("--port")?;
                    port = Some(raw.parse().map_err(|err| format!("--port {raw}: {err}"))?);
                }
                "--model" => models.push(value("--model")?),
                "--device" => {
                    let raw = value("--device")?;
                    device = DeviceReq::parse(&raw).map_err(|err| format!("--device: {err:#}"))?;
                }
                "--precision" => {
                    let raw = value("--precision")?;
                    precision = Precision::parse(&raw).map_err(|err| format!("--precision: {err:#}"))?;
                }
                "--cache-dir" | "--models-dir" => cache_dir = Some(PathBuf::from(value(&flag)?)),
                "--revision" => revision = Some(value("--revision")?),
                "--dim" => {
                    let raw = value("--dim")?;
                    dim = raw.parse().map_err(|err| format!("--dim {raw}: {err}"))?;
                }
                "--max-length" => {
                    let raw = value("--max-length")?;
                    max_length = Some(raw.parse().map_err(|err| format!("--max-length {raw}: {err}"))?);
                }
                "--idle" => {
                    let raw = value("--idle")?;
                    idle = raw.parse().map_err(|err| format!("--idle {raw}: {err}"))?;
                }
                other => return Err(format!("unknown option {other} (see --help)")),
            }
        }

        let mut listen = listen.unwrap_or_else(|| SocketAddr::from(([127, 0, 0, 1], 0)));
        if let Some(host) = host {
            let ip = host.parse().map_err(|err| format!("--host {host}: {err}"))?;
            listen.set_ip(ip);
        }
        if let Some(port) = port {
            listen.set_port(port);
        }
        for id in &models {
            if identity::registry_row(id).is_none() {
                return Err(format!(
                    "--model {id}: not in embroider's registry (one of: {})",
                    registry_ids().join(", ")
                ));
            }
        }
        Ok(Some(Options {
            listen,
            device,
            precision,
            cache_dir,
            revision,
            dim,
            max_length,
            idle: Duration::from_secs(idle),
            models,
            token_stdin,
        }))
    }
}

/// Every model id embroider's registry lists, for the bad-`--model` message.
fn registry_ids() -> Vec<String> {
    let mut ids: Vec<String> = embroider::builtin_models().iter().map(|spec| spec.id.to_string()).collect();
    ids.extend(embroider::builtin_tasks().iter().map(|spec| spec.id.to_string()));
    ids
}

async fn serve(options: Options, token: Option<Arc<str>>) -> Result<(), String> {
    // Once, before the first session: the device policy lives in this call's
    // env (`ORT_DYLIB_PATH`) and the report rides `/health`.
    let report = match embroider::configure_runtime(None, &[]) {
        Ok(report) => report,
        Err(err) => {
            eprintln!("silk-onnx-serve: ONNX Runtime is not configured: {err:#}");
            json!({"error": format!("{err:#}")})
        }
    };
    let host = identity::Host {
        device: options.device,
        precision: options.precision,
        cache_dir: options.cache_dir.clone(),
        revision: options.revision.clone(),
        dim: options.dim,
        max_length: options.max_length,
        partner_max_length: None,
    };
    let listener = tokio::net::TcpListener::bind(options.listen)
        .await
        .map_err(|err| format!("cannot bind {}: {err}", options.listen))?;
    let address = listener.local_addr().map_err(|err| format!("cannot read the bound address: {err}"))?;
    let (shutdown, stop) = tokio::sync::watch::channel(false);
    // Before the first request is served: a host whose parent is already gone
    // must not start taking work.
    if options.token_stdin {
        watch_stdin(shutdown.clone());
    }
    let app = Arc::new(routes::App {
        pool: Arc::new(models::Pool::new(host.clone())),
        converters: Arc::new(convert::ConverterPool::new(options.cache_dir.clone(), options.idle)),
        declared: options.models.clone(),
        host,
        runtime: report,
        bound: address,
        token,
        shutdown,
    });

    // One line, one JSON object: a manager reads the port and the pid and
    // never parses a log.
    println!("{}", json!({"url": format!("http://{address}"), "pid": std::process::id()}));
    use std::io::Write;
    let _ = std::io::stdout().flush();
    eprintln!("silk-onnx-serve: listening http://{address}");
    // An address chosen on purpose is served as asked, but never silently: no
    // authentication, and `/v1/convert` touches any path it is given.
    if let Some(warning) = routes::exposure_warning(&address) {
        eprintln!("silk-onnx-serve: WARNING: {warning}");
    }

    if !options.idle.is_zero() {
        let pool = Arc::clone(&app.pool);
        let converters = Arc::clone(&app.converters);
        let idle = options.idle;
        let period = Duration::from_secs((idle.as_secs() / 4).clamp(1, 60));
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(period);
            ticker.tick().await;
            loop {
                ticker.tick().await;
                idle_tick(Arc::clone(&pool), Arc::clone(&converters), idle).await;
            }
        });
    }

    // A loopback bind answers loopback names only (DNS rebinding); an
    // address chosen on purpose is served as asked.
    let router = routes::router(app);
    let router = if address.ip().is_loopback() {
        router.layer(axum::middleware::from_fn(routes::loopback_host_only))
    } else {
        router
    };
    axum::serve(listener, router)
        .with_graceful_shutdown(stop_signal(stop))
        .await
        .map_err(|err| format!("server failed: {err}"))?;
    eprintln!("silk-onnx-serve: stopped");
    Ok(())
}

/// Ctrl+C, SIGTERM where the platform has it, `/admin/shutdown`, or the
/// parent closing this process's stdin.
///
/// The admin route flips a `watch` channel: the request is kept, so a client
/// that shuts the host down before the server polls this future still stops it.
async fn stop_signal(mut stop: tokio::sync::watch::Receiver<bool>) {
    let requested = async {
        let _ = stop.wait_for(|down| *down).await;
    };
    tokio::select! {
        _ = shutdown_signal() => {}
        _ = requested => {}
    }
}

/// Ask for a clean stop when this process's stdin reaches end-of-file.
///
/// A manager hands the token over on stdin with `--token-stdin` and then keeps
/// the write end open for as long as it lives, so EOF is the parent closing the
/// pipe — or dying and letting the OS close it. Two things follow: a sidecar
/// cannot outlive a Silk that was killed, and a host that was started from a
/// terminal without `--token-stdin` is not shut down by the shell's stdin, which
/// is why this only runs for that flag.
///
/// A plain thread and not a task: `std::io::Stdin` blocks, and a parked worker
/// thread is not what a server wants.
fn watch_stdin(stop: tokio::sync::watch::Sender<bool>) {
    std::thread::spawn(move || {
        use std::io::Read;
        let mut stdin = std::io::stdin();
        let mut sink = [0u8; 256];
        loop {
            match stdin.read(&mut sink) {
                Ok(0) => break,
                Ok(_) => {}
                Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
                Err(err) => {
                    eprintln!("silk-onnx-serve: cannot read stdin: {err}");
                    break;
                }
            }
        }
        eprintln!("silk-onnx-serve: the parent closed stdin; stopping");
        stop.send_replace(true);
    });
}

/// One idle tick: close idle converters and unload idle views. Both tear down
/// ONNX sessions, so neither runs on an async thread.
async fn idle_tick(pool: Arc<models::Pool>, converters: Arc<convert::ConverterPool>, idle: Duration) {
    let closed = tokio::task::spawn_blocking(move || converters.release_idle()).await.unwrap_or(0);
    if closed > 0 {
        eprintln!("silk-onnx-serve: closed {closed} idle converter(s)");
    }
    for handle_id in pool.sweep(idle).await {
        eprintln!("silk-onnx-serve: {handle_id} unloaded after {}s idle", idle.as_secs());
    }
}

/// Ctrl+C, or SIGTERM where the platform has it.
async fn shutdown_signal() {
    let ctrl_c = async {
        if let Err(err) = tokio::signal::ctrl_c().await {
            eprintln!("silk-onnx-serve: cannot listen for Ctrl+C: {err}");
            futures::future::pending::<()>().await;
        }
    };
    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut signal) => {
                signal.recv().await;
            }
            Err(err) => {
                eprintln!("silk-onnx-serve: cannot listen for SIGTERM: {err}");
                futures::future::pending::<()>().await;
            }
        }
    };
    #[cfg(not(unix))]
    let terminate = futures::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn host() -> identity::Host {
        identity::Host {
            device: DeviceReq::Cpu,
            precision: Precision::Auto,
            cache_dir: None,
            revision: None,
            dim: 0,
            max_length: None,
            partner_max_length: None,
        }
    }

    #[tokio::test]
    async fn the_idle_tick_releases_a_warm_converter() {
        let pool = Arc::new(models::Pool::new(host()));
        let converters =
            Arc::new(convert::ConverterPool::new(Some(std::env::temp_dir()), Duration::from_secs(1)));
        let entry = converters.acquire(&json!({"routing_mode": "never"})).expect("acquire");
        assert_eq!(converters.report().len(), 1, "the converter is warm");
        entry.age(10);

        idle_tick(Arc::clone(&pool), Arc::clone(&converters), Duration::from_secs(1)).await;
        assert!(converters.report().is_empty(), "the idle tick must close an idle converter");
    }
}
