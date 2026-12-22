# Silk

A local-first agentic runtime for the [Weave](https://github.com/opticsWolf/Weave)
visual workflow framework — exposed as Weave nodes.

Silk is a **pure Rust Cargo workspace**. It brings autonomous tool-calling
agents into a Weave canvas:

- **Model layer** — GGUF inference through `llama-server` pools, remote
  endpoints, the local classifier and the ensemble router
- **ToolBox** — sandboxed file, search and plan tools with hard role
  enforcement, plus WASM (`weave:fn`) and MCP tools
- **Agent loop** — the autonomous tool-calling loop that `silk-cli run`, an ACP
  session and every agent node share, with reflection, compaction and cost
  accounting
- **Node kinds** — one declaration, one kernel and one port validator per kind,
  handed to Weave as JSON
- **Runtime** — model pools, the `embroider` and `bobine-plugin` Weave plugin
  hosts, the Brocart knowledge-graph client, the session OKFgraph server, MCP
  sessions, ledgers and the tool loader, built once per process and looked up
  by id

There is no Python package, plugin manifest or Python CI any more. The last
commit that carried one is tag **`v0.1-python-archive`**; its architecture,
node, tool and open-topics documents are kept, with a banner, under
[`docs/archive/`](docs/archive/README.md).

## Repository layout

```
Cargo.toml          the workspace: 12 crates, 1 binary, xtask
crates/
  silk-wire         the values on a Silk wire: serde types only, no socket or pool in them
  silk-core         the agent loop, tool box, roles, hooks, compaction, usage limits
  silk-ledger       what Silk remembers: session database (OKFgraph), task, history and cost ledgers
  silk-sandbox      what a tool may touch, checked where it is touched
  silk-tools        the Tier 1 tools: files, search, plan, context, toolchain, wasm
  silk-acp          Silk as an ACP agent, and an ACP client for external agents
  silk-models       model pools, llama-server, endpoints, classifier, ensemble
  silk-okf          the OKFgraph lane: the Brocart knowledge-graph client, and `canette` / `okf serve --mode session` for the session database
  silk-mcp          MCP servers as Tier 3 tools, one live session per server
  silk-runtime      one `Arc<SilkRuntime>` per process; every manager built once
  silk-nodes        the node kinds: declaration, kernel and port validator
  silk-gpui         the views a Weave window draws (outside `default-members`)
bins/
  silk-cli          `silk-cli run`, `silk-cli acp`
contracts/          byte copies of Weave's `weave:fn@1.0` and `weave-declaration-2`
fixtures/v7/        four native v7 `.weave` graphs the declarations are tested against
xtask/              `cargo xtask pins`: the pin and dependency invariants
docs/               design notes; `docs/archive/` is the retired Python-era set
```

## Build and test

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo xtask pins --weave <Weave>/rust/Cargo.lock
cargo deny check
```

`silk-gpui` is left out of `default-members`, so a host without GUI system
libraries still builds and tests the rest of the workspace. Ask for it by name
(`cargo test -p silk-gpui`) or use `--workspace`.

`crates/silk-wire/tests/contracts.rs` always holds each vendored contract file
to the SHA-256 in `crates/silk-wire/src/contracts.rs`; its second test compares
them with Weave's own copies. Point `WEAVE_CONTRACTS` at a Weave checkout's
`crates/weave-contracts/contracts` (a sibling `../Weave` is found on its own),
and where no Weave checkout can exist, `SILK_OFFLINE=1` skips that comparison.

## Plugin hosts (`embroider`, `bobine-plugin`)

ONNX Runtime lives in two Weave plugins, not in Silk: `opticswolf/embroider`
(binary `embroider`, package `embroider-plugin`) serves models and
`opticswolf/bobine` (binary `bobine-plugin`) converts documents. Silk speaks
HTTP to them.

- **Lookup order:** an explicit `OnnxConfig::exe`, then `SILK_EMBROIDER` /
  `SILK_BOBINE`, then the installed Weave plugin directory
  `~/.weave/plugins/opticswolf/<embroider|bobine>/bin/<binary>`, then `PATH`.
- **Joining:** before spawning, Silk checks `<state_dir>/weave-plugins/<name>.json`
  (plugin-common's `WEAVE_PLUGINS_STATE_DIR`, or bobine's `WEAVE_STATE_DIR` /
  `~/.weave`) and trusts a record only when its pid is alive and `GET /health`
  agrees on the pinned `embroider` version (`0.17.1`). A joined host is not
  Silk's to stop; a spawned one gets `--listen 127.0.0.1:0 --idle 0
  --device <word>` (bobine also gets `--token-stdin`) and is read from its
  one-line `{url, pid}` stdout announcement. Silk never passes `--reuse` with
  `--token-stdin`.
- **Versions:** `--version` is accepted with the `embroider-plugin` and
  `bobine-plugin` prefixes and must carry `(embroider 0.17.1)`; bobine's own
  `/health` (`bobine_version` `0.13.0`, `embroider_version` `0.17.1`,
  `warm_converters[]`) is checked too.
- **Tokens:** Silk hands a token to a spawned bobine over stdin
  (`--token-stdin`); embroider's loopback admin routes are open, so it is
  spawned without that flag and no token line is written. For a manually
  started or joined host the documented variable is `BOBINE_PLUGIN_TOKEN` for
  bobine (which also reads `SILK_ONNX_TOKEN` as a fallback); embroider reads
  `SILK_ONNX_TOKEN`. A configured token is sent as the admin bearer token for
  loopback and non-loopback hosts alike.

## Knowledge graphs (`brocart`)

Knowledge-graph node kinds live in the `opticswolf/brocart` plugin (package
`brocart-plugin`, binary `brocart`, RPC namespace `brocart.*`), not in Silk.
Silk keeps `silk.okf_tools` and calls Brocart over loopback HTTP:

- **Lookup order:** an explicit `BrocartConfig::exe`, then `SILK_BROCART`,
  then the installed plugin directory
  `~/.weave/plugins/opticswolf/brocart/bin/brocart[.exe]` (or directly in
  `.../brocart/`), then `PATH`.
- **Joining:** Silk reads plugin-common's discovery record
  (`<state_dir>/brocart.json`, `WEAVE_PLUGINS_STATE_DIR` overrides the
  directory, with the platform state-directory fallbacks) and trusts it only
  when its pid is alive and `GET /health` answers. Otherwise it starts the
  binary with `--listen 127.0.0.1:0 --idle-exit <secs>` and reads its one-line
  `{url, pid}` announcement.
- **Calls:** every graph operation first calls `POST /graphs/ensure` with
  `db_path` (and optional `bundle_root`, `model_id`, `embedding_dim`), then
  `POST /rpc` with `brocart.search`, `brocart.read`, `brocart.ingest`,
  `brocart.import`, `brocart.traverse`, `brocart.reembed`, `brocart.pin_info`
  or `brocart.op`.
- **Manifest:** Silk has no `weave-plugin.toml`; when one is added it needs
  `requires = ["opticswolf/brocart >=0.1, <0.2"]` and `calls = ["brocart"]`.

## Session database server

Each workspace's session database (`<workspace>/.silk/session.okf`) is served
by OKFgraph's session server. Silk prefers the lean session-only binary
**`canette`** (OKFgraph 0.21's M1b server: the session ops only, no ONNX
Runtime or image codecs) and falls back to **`okf serve --mode session`** when
no `canette` is found. Knowledge graphs are served by the `opticswolf/brocart`
plugin instead; Silk keeps `silk.okf_tools` and calls Brocart over `brocart.*`
JSON-RPC (`silk-okf`'s `Brocart` client).

Lookup order (M1b):

1. `canette` from an explicit `DaemonOptions::canette`, then `SILK_CANETTE`;
2. `~/.weave/silk/bin/canette[.exe]` (the sidecar folder where Weave installs
   `okf`);
3. `canette[.exe]` on `PATH`;
4. when no `canette` is found, `okf` from `DaemonOptions::exe`, `SILK_OKF`,
   `~/.weave/silk/bin/okf[.exe]`, or `PATH`, started with
   `okf serve --mode session`.

Silk logs which server a session database start uses. A server that cannot
start still refuses the chat with the typed D4 error (never a silent file
fallback); a non-session op sent to a session-mode server comes back as
`FEATURE_DISABLED` and is surfaced as the typed
`Error::SessionModeRefused` — a Silk bug, never retried.

## How Weave gets Silk

Weave consumes Silk as a **pinned git tag**, the way it consumes Lace-gpui, and
adapts it in its own `weave-silk` crate. The dependency runs one way only: Weave
calls Silk, never the reverse. What crosses the boundary is JSON —
declarations and port values in, kernel results and live frames out — so
neither workspace needs the other's types.

A Weave tree that still checks this repository out at `weave/plugins/silk` now
finds the Rust workspace there; the Python package that used to sit at that path
is unchanged on tag `v0.1-python-archive`.

## Docs

- The authoritative design and milestone plan is Weave's
  `docs/SILK_RUST_PLAN.md`; `crates/silk-nodes/README.md` documents the node
  contract and how to add a kind.
- [`crates/silk-core/tests/parity/README.md`](crates/silk-core/tests/parity/README.md) —
  the 42 frozen parity scenarios, and what the Rust loop is allowed to do
  differently.
- [`docs/archive/`](docs/archive/README.md) — the Python era's architecture,
  node, tool and open-topics documents, archived rather than deleted.

## License

Licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0-only)**. See [LICENSE](LICENSE) and [LICENSES/AGPL-3.0-only.txt](LICENSES/AGPL-3.0-only.txt).
