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
goes to stderr. `OnnxSidecarManager` (`silk-runtime::onnx`) reads that line,
verifies `GET /health` reports embroider 0.16.1, and refcounts **leases** —
one per `POST /admin/load` pin and one per converter — so the process lives
exactly as long as Silk uses it. Ctrl+C (and SIGTERM on Unix) shuts down
gracefully, and so does `POST /admin/shutdown`.

## Routes

| Route | Serves | Shape |
|---|---|---|
| `GET /health` | — | `{ok, status, engine, engine_version, ort_dylib, providers, device, requested_device, loaded[], views[], pins{}, warm_converters[] (each with `busy`), auth, exposed, warning, runtime{}}` |
| `GET /v1/models` (and `/models`) | identity | `{"object":"list","data":[identity, ...]}` — okfgraph's `docs/external-api.md` |
| `POST /v1/embeddings` | `embed` | OpenAI embeddings shape, `task`/`input_type`, `dimensions` must equal the served width |
| `POST /v1/images/embeddings` | `vision` | base64 images, one embedding each |
| `POST /v1/rerank` (and `/rerank`) | `rerank` | `{model, object, results:[{index, relevance_score}], usage}` — standard and TEI request dialects |
| `POST /v1/systemone` (and `/systemone`) | `decide`, `decide-laya`, `decide-2b` | llama.cpp's typed decisions |
| `POST /tokenize` | every text model | `{tokens:[...], count}`, capped at the ceiling; answered from the tokenizer, never behind the session lock an inference holds |
| `POST /v1/convert` | bobine | NDJSON: `{"page","total"}` lines, then the result (or `{"error","path"}`) |
| `GET /views/{handle_id}/v1/models` (and `/models`) | one view | `{"object":"list","data":[…]}` — exactly one row: that view's own identity |
| `POST /views/{handle_id}/v1/embeddings`, `/v1/images/embeddings`, `/v1/rerank`, `/v1/systemone` | one view | the same wire as the unscoped routes, pinned to one loaded (model, revision, precision, width, max_length) |
| `POST /views/{handle_id}/tokenize` | one view | `{tokens, count}` from that view's tokenizer, capped at the view's ceiling |
| `POST /admin/load` | — | `{model_id, revision?, precision?, dim?, max_length?, partner_max_length?}` → `{ok, handle_id, model_id, kind, dim, max_length, precision, revision, device, space, refcount, engine_refcount, endpoint}` |
| `POST /admin/unload` | — | `{handle_id}` (or the `{model_id, …}` the load took) → `{ok, unloaded, view_refcount, engine_dropped}` |
| `POST /admin/shutdown` | — | `{ok, shutting_down: true}`; the server stops after answering |

A route asked for a model of another kind answers `501`; a malformed request
`400`; an unknown route `404`; a failed open or run `500`. The body limit is
32 MiB, as in `python -m embroider.serve`.

`/admin/load` is the pin the manager holds: it opens (or reuses) the session
for one `(model, revision, precision, max_length)` — the **engine** tier — and
one **view** at `dim`, then answers the handle the scoped routes take. Its
`endpoint` is `http://127.0.0.1:<port>/views/<handle_id>/v1`, which is exactly
the `endpoint_url` okfgraph's lane B takes: a graph pins raw integers from a
host without a second runtime in the process. `/admin/unload` drops one pin;
the last pin on a view closes it, and the last view on an engine closes the
session.

One handle is one model, and `GET /views/<handle_id>/v1/models` answers with
that one row. okfgraph's `ExternalEmbedder` and `ExternalVision` both take the
first `engine = "embroider"` row of the list they are pointed at, and each
refuses a host whose first row serves the other kind — a vision row appended
under a text handle is invisible to `ExternalVision::open`, and a text row
under a vision handle breaks it. So the image lane takes its **own**
`/admin/load` lease on the vision model and points `image_endpoint_url` at
`.../views/<vision_handle>/v1`; the vision row names the text model it shares
a vector space with (`text_partner`, `text_partner_space`), which is what the
image client checks against the graph's text space.

That partner space has to be the one the text lease *serves*, so a vision
slot's `/admin/load` accepts `partner_max_length`: the ceiling of the text
lease its images will be compared with. Omitted, the host aligns to the text
lease it already serves for the partner when that lease pinned a ceiling, and
otherwise falls back to the partner's registry row — which is exactly what an
unpinned host published before the field existed. `silk-runtime`'s
`OnnxSidecarManager` fills the field in itself from the pins it holds, so a
graph that pins both leases through Silk never has to.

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
| `--idle` | `600` | unload a model (and close an idle converter) after this long unused; `0` keeps everything until the process stops. Views opened by `/admin/load` stay until `/admin/unload` |
| `--token-stdin` | off | read the admin bearer token from **one line on stdin** at startup (else `SILK_ONNX_TOKEN`); without either, the admin routes are loopback-only and unauthenticated |
| `-V`, `--version` | — | `silk-onnx-serve <crate> (embroider 0.16.1)`: the manager greps both halves before it spawns a host |

Models open lazily on the first request that names them (or `/admin/load`) and
stay warm until the idle sweep; every scoped `/views/*` call (and the end of an
inference) resets a view's idle timer, so a handle a caller is working through
is never swept between two of its requests. A converter follows the same rule. `/v1/models`
answers identities without opening a session: the precision tier, revision,
width and ceiling are the ones `open()` would resolve, and a test pins that the
pre-load row equals the loaded one.

`--token-stdin` exists so the token is never on a command line, where every
process on the machine can read it: `OnnxSidecarManager` generates 64 hex
characters per host, writes them to the child's stdin and closes it, and sends
`Authorization: Bearer <token>` on every `/admin/*` call. `/health` says
`"auth": "bearer"` and never the token itself.

The manager starts a host with `--idle 0`. The idle timer is Silk's
(`onnx_idle`, ten minutes by default): a host that unloaded a view or exited on
its own would take a lease's pin with it, so the process is left with no
lifecycle of its own and is stopped with `POST /admin/shutdown`.

`/health` never waits for a model or a converter that is in use: the session
facts are read once at load, and a converter busy with a conversion reports
`"busy": true` with its `describe` omitted. Only `/v1/convert` itself waits for
its converter, and a conversion stops at the next page when its client stops
reading the NDJSON answer.

## Exposure

The model wire has no authentication, and `/v1/convert` reads the file it is
given and writes into the directory it is given. The admin routes
(`/admin/load`, `/admin/unload`, `/admin/shutdown`) take a bearer token when one
is configured (`--token-stdin` or `SILK_ONNX_TOKEN`); without one they are
loopback-only and unauthenticated, and `/health` answers `"auth": "none"`.
It binds `127.0.0.1` by default and,
on a loopback bind, refuses requests whose `Host` header is not a loopback name
(DNS rebinding): the name has to *be* loopback, so `[::1]evil.com` is refused
like any other foreign name, and the `Bearer` scheme is matched
case-insensitively as RFC 7235 requires (the token itself is not). A bind outside loopback (`--host 0.0.0.0`, a LAN address) is
served as asked, but it prints a warning naming the risk at startup, and
`/health` answers `"exposed": true` with that same warning as a string. Only
expose it to something that could call `/v1/convert` anyway.

## Deliberate differences from the Python hosts and the plan

- **One process, many models.** `python -m embroider.serve` serves one model of
  one kind (`--kind`); this host takes `--model` repeatedly and resolves each
  model's kind from embroider's registry. `/v1/models` lists the declared models
  in order, then anything else a request opened; `?model=`/`?kind=` narrow it.
  A scoped list is never a mixture: each handle publishes its own row only, so
  the text lane and the image lane each point a client at their own handle
  instead of agreeing on which row comes first.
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
- **`/admin/{load,unload,shutdown}` are the admin surface, and load answers a
  handle.** `/admin/load` opens a two-tier session — one engine per `(model,
  revision, precision, max_length)`, one view per `dim` — and returns
  `handle_id` plus the `endpoint` the scoped routes live at. Refcounts that
  decide *process lifetime* live in Silk's `OnnxSidecarManager`, not here: the
  host keeps only the counts it can enforce (a view's pins, an engine's views).
  `/admin/unload` therefore takes a `handle_id` (or the same `{model_id, …}` the
  load took) and never a process.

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

# The manager side: real processes, `--version` and `/health` pins, the
# resolved device, the idle timer, /admin/shutdown. Build this binary, then
# run the manager tests:
cargo build -p silk-onnx-serve && cargo test -p silk-runtime --test onnx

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
