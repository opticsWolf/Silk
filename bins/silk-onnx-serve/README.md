# `silk-onnx-serve`

ONNX Runtime's one process in the Silk stack (SILK_RUST_PLAN §11.2, milestone
M-S7). It serves embroider's models and bobine's converter over HTTP, so
`weave-gpui.exe` never links `ort` and a second runtime never sits beside a GPU
driver.

```sh
silk-onnx-serve --listen 127.0.0.1:0 --model google/embeddinggemma-2 --dim 512
# stdout, one line: {"url":"http://127.0.0.1:52341","pid":12345}
```

The bound URL and the pid arrive as one JSON line on stdout; everything else
goes to stderr. `OnnxSidecarManager` reads that line, refcounts the models and
stops the process when nothing is loaded. Ctrl+C (and SIGTERM on Unix) shuts
down gracefully.

## Routes

| Route | Serves | Shape |
|---|---|---|
| `GET /health` | — | `{ok, status, engine, engine_version, ort_dylib, providers, device, loaded[], pins{}, warm_converters[] (each with `busy`), exposed, warning, runtime{}}` |
| `GET /v1/models` (and `/models`) | identity | `{"object":"list","data":[identity, ...]}` — okfgraph's `docs/external-api.md` |
| `POST /v1/embeddings` | `embed` | OpenAI embeddings shape, `task`/`input_type`, `dimensions` must equal the served width |
| `POST /v1/images/embeddings` | `vision` | base64 images, one embedding each |
| `POST /v1/rerank` (and `/rerank`) | `rerank` | `{model, object, results:[{index, relevance_score}], usage}` — standard and TEI request dialects |
| `POST /v1/systemone` (and `/systemone`) | `decide`, `decide-laya`, `decide-2b` | llama.cpp's typed decisions |
| `POST /tokenize` | every text model | `{tokens:[...], count}` |
| `POST /v1/convert` | bobine | NDJSON: `{"page","total"}` lines, then the result (or `{"error","path"}`) |
| `POST /admin/load`, `/admin/unload` | — | `{model}` |

A route asked for a model of another kind answers `501`; a malformed request
`400`; an unknown route `404`; a failed open or run `500`. The body limit is
32 MiB, as in `python -m embroider.serve`.

The `space` string in an identity is the vector-space pin
(`embroider/<model>@<revision>:<precision>:<dim>:<max_length>:<tuning>:v1`).
Equal `space` means identical vectors: this host's `embed` row was checked
against okfgraph's in-process lane (lane A) at `abs = 0` over a 42-row bundle.

## Flags

| Flag | Default | Meaning |
|---|---|---|
| `--listen` | `127.0.0.1:0` | bind address; `--host`/`--port` override its parts. A non-loopback bind prints a warning at startup |
| `--model <id>` | none | a model this host serves (repeatable); the kind comes from embroider's registry |
| `--device` | `auto` | `auto`, `cpu`, `cuda` |
| `--precision` | `auto` | `auto`, `fp32`, `fp16`, `int8`, `q8` |
| `--cache-dir`, `--models-dir` | hub default | Hugging Face hub cache |
| `--revision` | tier pin | branch, tag or sha |
| `--dim` | `0` (native) | embed/vision width |
| `--max-length` | the model's | token ceiling |
| `--idle` | `600` | unload a model (and close an idle converter) after this long unused; `0` keeps everything |

Models open lazily on the first request that names them (or `/admin/load`) and
stay warm until the idle sweep; a converter follows the same rule. `/v1/models`
answers identities without opening a session: the precision tier, revision,
width and ceiling are the ones `open()` would resolve, and a test pins that the
pre-load row equals the loaded one.

`/health` never waits for a model or a converter that is in use: the session
facts are read once at load, and a converter busy with a conversion reports
`"busy": true` with its `describe` omitted. Only `/v1/convert` itself waits for
its converter, and a conversion stops at the next page when its client stops
reading the NDJSON answer.

## Exposure

This host has no authentication, and `/v1/convert` reads the file it is given
and writes into the directory it is given. It binds `127.0.0.1` by default and,
on a loopback bind, refuses requests whose `Host` header is not a loopback name
(DNS rebinding). A bind outside loopback (`--host 0.0.0.0`, a LAN address) is
served as asked, but it prints a warning naming the risk at startup, and
`/health` answers `"exposed": true` with that same warning as a string. Only
expose it to something that could call `/v1/convert` anyway.

## Deliberate differences from the Python hosts and the plan

- **One process, many models.** `python -m embroider.serve` serves one model of
  one kind (`--kind`); this host takes `--model` repeatedly and resolves each
  model's kind from embroider's registry. `/v1/models` lists the declared models
  in order, then anything else a request opened; `?model=`/`?kind=` narrow it.
  okfgraph reads the *first* `engine = "embroider"` row, so a host that must
  serve an image lane declares the vision model first (or runs its own
  process).
- **Identity needs no session.** Python opens the model at startup because
  `describe()` reads the session; here the registry, the hub cache and the
  device policy answer the same fields, and a live test asserts the two agree.
- **`--host`/`--port` became `--listen`** (`--host`/`--port` still work as
  overrides), and the announcement line is JSON on stdout instead of
  `listening <url>` on stderr.
- **`--device dml` is refused.** embroider 0.16's `DeviceReq` is
  `auto`/`cpu`/`cuda`; DirectML is an ORT provider behind its own feature, not a
  device request. The error names the three words it takes.
- **`/health` has no `ort_version`.** `ort` 2.0-rc exposes no version string
  through its public API, so the answer carries `ort_dylib`,
  `ort_dylib_exists`, `providers`, `device` and embroider's full
  `runtime_report` instead. `ort_version` reads `null` rather than a guess.
- **Images are resampled with the `image` crate**, not Pillow: same slot grid,
  same model, same space, but not bit-identical pixels to a Python host (Pillow
  antialiases on downscale, Catmull-Rom here does not).
- **`/v1/convert` streams NDJSON from bobine's own pool code.** bobine 0.10
  converts PDF/DOCX/PPTX/XLSX (and text) to Markdown; JATS goes through its own
  parser; an `.html` file takes bobine's text fallback, so the plan's "HTML →
  Markdown" is whatever bobine 0.10 does for HTML (plain text), not a second
  converter.
- **`POST /admin/load|unload` take `{model}` only.** Refcounts live in Silk's
  `OnnxSidecarManager`, which owns the process lifetime; the host keeps no
  counts it could not enforce.

## ONNX Runtime stays in this binary

`ort` is banned for every other crate: `deny.toml` names `ort`'s direct parents
(`embroider` and `bobine`) as its only wrappers, and `cargo xtask pins` fails
when any other workspace member reaches `ort` — the
`cargo tree -e normal -p <library>` answer, read out of `Cargo.lock` without
building. This package names `ort` nowhere: embroider 0.16.1 requires
`ort = "=2.0.0-rc.13"` itself, and embroider does not compile against
2.0-rc.15.

## Tests

```sh
# Routes that open no session (identity, refusals, convert paths):
cargo test -p silk-onnx-serve --test routes

# Real weights and real conversions (ignored: they open ONNX sessions):
export ORT_DYLIB_PATH='<venv>/Lib/site-packages/onnxruntime/capi/onnxruntime.dll'
HF_HUB_OFFLINE=1 cargo test -p silk-onnx-serve --test live -- --ignored --nocapture
```

The lane B proof runs from the OKFgraph checkout, against a host started with
`--model google/embeddinggemma-2 --dim 512 --precision fp32`:

```sh
OKF_LANE_B_URL=http://127.0.0.1:8091 \
  cargo test --features cli,server,mcp --test lane_parity -- --ignored --nocapture
```

`tests/fixtures/tiny.pdf`, `sample.pdf` and `sample.docx` are small fixtures
copied from OKFgraph's `parity/fixtures/` for the converter test.
