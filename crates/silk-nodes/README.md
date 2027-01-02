# `silk-nodes`

Silk's node kinds (SILK_RUST_PLAN §5.3, §15, §18; milestone **M-S9d**). Python's
`nodes/` is 16k lines, most of it Qt layout; what is left is three things per
kind, and this crate is those three:

| | what it is | where |
|---|---|---|
| **declaration** | what a kind *is*, as `weave-declaration-2` JSON (R3) | `declarations/<kind>.json` |
| **kernel** | what it *computes* (§15.2) | `src/kinds/<kind>.rs` |
| **validator** | what a *port* carries (§5.3) | `src/ports.rs` |

It does **not** depend on Weave. What crosses into Weave is JSON; `weave-silk`
parses each declaration with Weave's own `Declaration` type and wraps each kernel
in a `weave_core::Kernel` (§17.1). Nothing here renders: a renderer lives in
`silk-gpui` (§16).

```
contracts/weave-declaration-2.schema.json   a byte copy of Weave's schema (+ digest)
declarations/<kind>.json                    the declarations, one per kind
src/kernel.rs     SilkKernel, SilkCx, LiveSink, PortValues, Outputs, NodeError, ActionOutcome
src/sinks.rs      PrintSink (silk-cli), RecordingSink (tests)
src/ports.rs      validate(port_type, &Value) for all 24 port types
src/registry.rs   KindEntry, catalog() and kind(id)
src/kinds/        one module per kind: DECLARATION, ENTRY, the kernel
src/contract.rs   the schema's rules, restated (no JSON Schema crate in the lock)
src/declaration.rs the readers, and control_violations for a saved node's params
tests/            contract, every validator, the form R kinds, the v7 fixtures
```

`fixtures/v7/` — at the repository root, not here, because it is a repository-wide
fixture set — holds four native v7 `.weave` graphs, one per wiring shape a person
builds first, with a `README.md` that describes each and the two places the
declarations decided against the sketch. `tests/v7_fixtures.rs` holds every node,
port, control and wire in them to this crate.

## V6 classes are unknown kinds, not aliases

A v6 graph names a class this crate no longer has — `SilkTaskNode`, `GGUFLNode`,
`SilkOnnxEmbedderNode`. None of them is a kind, so such a graph fails to load as
naming an unknown kind (OKFGRAPH plan §8.3 step 6: no legacy table, no
replacement hints). A declaration carries **no** `meta.supersedes` either:
Weave's `Catalog::add` would alias the old class onto the new kind, and the graph
would open with ports, controls and state that are not what it saved.

## Adding a kind

The worked example is `silk.task` (§15.1 row 10): read `src/kinds/task.rs` and
`declarations/silk.task.json` before starting.

1. **The declaration**: `declarations/<kind>.json`, with `"format":
   "weave-declaration-2"`, `"kind": "silk.<name>"`, `"module": "silk"`,
   `"language": "rust"`, `"provider": "process"`, `"capabilities"` covering every
   entry in `"effects"`, an `"on_click"` on every action,
   nested `"ports": {"inputs": [...], "outputs": [...]}` with each port's `"type"`,
   and `"state": {"api": <old node_state_api + 1>}`. **Not** `signature`: that is the hash
   of Weave's own canonical state shape (`Declaration::signature()`, weave-lint's
   WL170) and is Weave's to record with `update_state_manifest`; a copy here would
   drift from it silently. **Not** `meta.supersedes`: see above. A control V6
   built from a stock widget class declares the schema's own kind instead of
   `widget_class` (see *The standard controls*).
2. **The kernel**: `src/kinds/<kind>.rs` with `DECLARATION`, `ENTRY` and a `Send`
   struct implementing `SilkKernel`. `compute` takes `&PortValues` and
   `&mut SilkCx`, and returns `Outputs`; it may `cx.display/stream/progress/pulse`
   and nothing else. A kind that needs a pool, a ledger or a sidecar names it on
   a port and looks it up through `cx.runtime()` (§5) — never a socket or a
   handle of its own. Port a Python rule word for word where one exists
   (`inputs.text()` is Python's `text_input`).
3. **Register it**: add the `ENTRY` to `registry::KINDS`, in §15.1 row order, so
   `catalog()` reads like the plan.
4. **Fixture it**: add the kind to one of `fixtures/v7/`'s graphs (their README
   says which shape each is), with the ports and the persisted controls its
   declaration has, and run `cargo test -p silk-nodes --test v7_fixtures`.
5. `cargo test -p silk-nodes && cargo fmt --all -- --check && cargo clippy
   --workspace --all-targets -- -D warnings && cargo xtask pins`.

`silk-gpui`'s body and control renderers are a separate step (`silk-gpui`, §16):
form **D** kinds need none, **R** and **C** kinds (§15.1's *Form* column) register
one there.

## The three counts

All **52 kinds** are registered (42 form D + 7 form C + 3 form R: §15.1 rows 1, 2
and 4 — `silk.agent`, `silk.orchestrator`, `silk.prompt`). 37 of them are §15.1's
rows; 14 are §20's new kinds (`silk.vram_manager` in M8 plus M-S10's 12 kinds:
`silk.okf_tools`, `silk.memory`, `silk.tool_loader`, `silk.sub_agent`,
`silk.graph_invoke`, `silk.map`, `silk.verify_gate`, `silk.human_gate`,
`silk.debate`, `silk.contract_net`, `silk.model_router`, and `silk.acp_agent`,
plus `silk.acp_worker`), and one is `silk.workspace` for git worktrees.

`silk.acp_worker` is the coding-agent worker node. It describes one external
coding agent — program, permissions, folder, toolset, role, a name and a
description — and appends it to a worker chain (`workers_in` to `workers`). It
never starts a program or opens a tool server, and because its declaration is
`native`, Weave evaluates it without anyone pressing Run. Wire its `workers`
output into an Orchestrator or a coding agent's `team`. A name that is missing
or already in the chain, or settings that cannot be used, show in its status
line and leave the chain unchanged. `silk.acp_agent` itself only runs the
coding agent; it no longer has a worker switch or a worker output.
The three knowledge-graph kinds (`silk.knowledge_graph`, `silk.okf_ingest`,
`silk.okf_query`) moved to the `opticswolf/brocart` plugin. **Zero `widget_class`
controls** remain:
`git grep '"widget_class"' declarations/` is empty, and `tests/contract.rs` fails
if one comes back.

The kinds that answer through [`compute_or_detach`](#the-detached-run-seam) are
the agent kinds (`silk.agent`, `silk.orchestrator`, `silk.acp_agent`) and
`silk.sub_agent` when the host gives it a live sink: a run is minutes long, so
it is registered, spawned and finished rather than computed. Without a live
sink `silk.sub_agent` answers inside `compute` like the other form D kinds.

## Tool mounting

`silk.agent`, the Orchestrator's workers and `silk.sub_agent` mount a toolset
through one function in `src/kinds/mount.rs`: file, knowledge, code and
toolchain tools, roots, permissions, workspace, and MCP tools. A ToolBox,
ToolSet or Role can carry the fixed row `mcp:*` in its tick list, meaning every
tool of the wired MCP servers that the Aggregator lets through; a plain saved
`server__tool` tick counts too, an unticked tool is not offered, and unknown
saved ticks are kept. The symbolic row is replaced by the real mounted names
before the role gate sees it. A starting server gets a short wait and a
missing server never stops a run: the status line says which server is missing
and why.

`ask_user` is a native tool offered beside the others and mounted whenever it
is ticked, including in a new ToolBox by default. It asks through
`ToolCtx.decisions` rather than the file or network layer, so a worker asks on
its own chain and a question never becomes an approval. A host that can show a
typed answer says so with `decision.list {typed_answers: true}`; an older host
never gets a question and the model is told the tool is unavailable. A coding
agent reaches `ask_user` over its local MCP tool server; the question pauses
that run's work clock and never fills the Allow/Deny control. OpenCode 2.1.4
cuts a single local MCP call after 12 hours — progress notifications do not
reset its timeout — so a question asked through OpenCode is cut then, though
Silk itself allows a question to wait 24 hours.

A node title travels from the host's `$title` beside `$uid` through `SilkCx`
into a delegated worker's spec (`title`, never `name`). It is display only:
cleaned and bounded, kept out of state and saved params, and never used as a
key. Delegated worker runs have ids of the form
`delegate-<parent run id>-<worker>`, so the same worker in two teams runs twice
and Stop reaches only its own child run.

## The detached-run seam

§15.3's one addition to the kernel seam, in `src/kernel.rs`, with no Weave type in
it — `weave-silk` maps each piece to `weave_core` one for one.

| here | `weave_core` |
|---|---|
| `ComputeOutcome::{Done, Detached}` | `KernelOutput::{Map, Detached}` |
| `DetachedLive` | `LiveHandle` |
| `DetachedOutcome::{Complete, Failed}` | `DetachedOutcome` |
| `SilkKernel::compute_or_detach` | `Kernel::compute_or_detach` |
| `SilkKernel::cancel_detached` | `Kernel::cancel_detached` |
| `SilkKernel::on_pulse` | an exec pulse on the context |

Every method is defaulted, so the forty-eight kinds that answer inside `compute`
are untouched: `compute_or_detach` is `compute` wrapped in `Done`. A kind that
detaches registers its run **before** it returns the token (so a Stop one
microsecond later still finds the control), forwards its events to
`SilkCx::detached_live`, and calls `finish` exactly once — including when it could
not resolve a model, which is the case that would otherwise be a stuck node.
`RecordingDetachedLive` (in `src/sinks.rs`) is the test double: it keeps every
`Frame` and hands the outcome back to `wait_outcome`, so `tests/form_r.rs` drives
the whole lifecycle with `silk_core::fake::FakeEngine` and no network.

## A saved node's controls

`declaration::control_violations(&declaration, &params)` is what a `.weave`
fixture is checked against: every name in a node's saved `params` is a control of
its kind, and every value is what that control (or its port type) carries. It is
in the library rather than in the test so Weave's own validators can call it, and
`tests/v7_fixtures.rs` runs it over every node of every fixture.

## The contract

`contracts/weave-declaration-2.schema.json` is a byte copy of Weave's
`weave-contracts/contracts/weave-declaration/2.0/declaration.schema.json`,
held to a SHA-256 by `tests/contract.rs` — and to `silk-wire`'s copy of the same
file, so a Weave revision is one digest change in both places (R3).

There is no JSON Schema validator in this workspace's lock file, so
`contract::violations` restates the schema's rules by hand (`additionalProperties:
false` for every object, the enums, the types, the one `x-<vendor>.<kind>`
pattern) and `tests/contract.rs` validates every registered kind against it. That
file also holds three v7 invariants: `declarations/` is exactly the registry (no
stray file, no missing kind), no declaration names a V6 widget class or
`meta.supersedes`, and every port datatype is a name Weave can resolve — its own
built-ins or one of `silk-wire`'s 24. The rest of R3's assurance is Weave's half:
`weave-silk` parses each declaration with Weave's own `Declaration` type, so drift
breaks CI in both repositories.

### The standard controls

A control V6 built from one of the five stock widget classes declares the
schema's own kind for it, and not `widget`: a `PathPickerWidget` or a
`PathHistoryPicker` is a `path` (with the picker's `mode`, its `filters`, and —
for the picker that remembers recent paths — a `history` size), a `SyncButton` is
an `action` (its `text` the declaration's, its click `on_action`'s), a `QSlider`
is an `int` with that slider's range and step, and a `_SharedCombo` a `choice`.
`git grep '"widget_class"' -- declarations/` is therefore **empty**.

Two numbers in that mapping are the declaration's to state rather than Python's
to hand over. A slider whose top Python read off the machine (the thread count)
declares the ceiling its own spin box holds. A history picker's `history` is one
size for every picker here, because `PathHistoryPicker.MAX_HISTORY` lives in
Weave's `weave.widgets` and not in this checkout: the declaration states how many
recent paths a picker shows, and ten is this repository's convention rather than
a copy of a constant it cannot see.

## Not here

No renderer (`silk-gpui`), no runtime manager (`silk-runtime`), no Weave types.
`silk-nodes` reaches none of `ort`, `lbug`, `pyo3`, SQLite or Qt, and
`cargo xtask pins` now checks that alongside `silk-runtime` (§3.3 invariant 2).
