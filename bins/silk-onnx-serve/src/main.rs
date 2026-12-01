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
//! Models open lazily on first use and stay warm until `--idle` expires, or
//! until `/admin/unload` says otherwise; Silk's `OnnxSidecarManager` reads the
//! `{url, pid}` line and owns the refcounts.

mod convert;
mod identity;
mod models;
mod routes;
mod systemone;
mod vision;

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
    --idle <SECS>          Unload a model (and close an idle converter) after
                           this long unused (default 600, 0 keeps everything
                           until the process stops)
    -h, --help             This text
    -V, --version          The version

ROUTES:
    GET  /health                  ok, engine, providers, loaded models, space pins
    GET  /v1/models               embroider identities (what okfgraph pins)
    POST /v1/embeddings           OpenAI embeddings shape
    POST /v1/images/embeddings    the vision slot, same space as its text partner
    POST /v1/rerank               Cohere/Jina shape (top_n honoured)
    POST /v1/systemone            embroider decide / decide-laya / decide-2b
    POST /tokenize                {tokens, count} from the model's tokenizer
    POST /v1/convert              bobine: PDF/DOCX/PPTX/XLSX/HTML -> Markdown (NDJSON)
    POST /admin/load              open a model now
    POST /admin/unload            drop a model now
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
    let runtime = match tokio::runtime::Builder::new_multi_thread().enable_all().build() {
        Ok(runtime) => runtime,
        Err(err) => {
            eprintln!("silk-onnx-serve: cannot start the async runtime: {err}");
            return ExitCode::from(3);
        }
    };
    match runtime.block_on(serve(options)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("silk-onnx-serve: {message}");
            ExitCode::from(3)
        }
    }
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
                    println!("silk-onnx-serve {}", env!("CARGO_PKG_VERSION"));
                    return Ok(None);
                }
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
        }))
    }
}

/// Every model id embroider's registry lists, for the bad-`--model` message.
fn registry_ids() -> Vec<String> {
    let mut ids: Vec<String> = embroider::builtin_models().iter().map(|spec| spec.id.to_string()).collect();
    ids.extend(embroider::builtin_tasks().iter().map(|spec| spec.id.to_string()));
    ids
}

async fn serve(options: Options) -> Result<(), String> {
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
    };
    let listener = tokio::net::TcpListener::bind(options.listen)
        .await
        .map_err(|err| format!("cannot bind {}: {err}", options.listen))?;
    let address = listener.local_addr().map_err(|err| format!("cannot read the bound address: {err}"))?;
    let app = Arc::new(routes::App {
        pool: Arc::new(models::Pool::new(host.clone())),
        converters: Arc::new(convert::ConverterPool::new(options.cache_dir.clone(), options.idle)),
        declared: options.models.clone(),
        host,
        runtime: report,
        bound: address,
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
        .with_graceful_shutdown(shutdown_signal())
        .await
        .map_err(|err| format!("server failed: {err}"))?;
    eprintln!("silk-onnx-serve: stopped");
    Ok(())
}

/// One idle tick: close idle converters and unload idle models. Both tear down
/// ONNX sessions, so neither runs on an async thread.
async fn idle_tick(pool: Arc<models::Pool>, converters: Arc<convert::ConverterPool>, idle: Duration) {
    let closed = tokio::task::spawn_blocking(move || converters.release_idle()).await.unwrap_or(0);
    if closed > 0 {
        eprintln!("silk-onnx-serve: closed {closed} idle converter(s)");
    }
    for id in pool.sweep(idle).await {
        eprintln!("silk-onnx-serve: {id} unloaded after {}s idle", idle.as_secs());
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
