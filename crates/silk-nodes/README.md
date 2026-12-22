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
src/ports.rs      validate(port_type, &Value) for all 23 port types
src/registry.rs   KindEntry, catalog(), and LEGACY_V6_CLASSES: the 40 V6 classes and their kinds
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

## The 40 V6 classes are refused, not aliased

A v6 graph names a class this crate no longer has — `SilkTaskNode`, `GGUFLNode`,
`SilkOnnxEmbedderNode`. `registry::LEGACY_V6_CLASSES` is the whole list, with the
`silk.*` kind that replaces each, and a declaration carries **no**
`meta.supersedes`: Weave's `Catalog::add` would alias the old class onto the new
kind, and the graph would open with ports, controls and state that are not what it
saved, without a word said about it. Instead Weave's Silk version guard asks
`is_legacy_v6_class(class)` and answers with `legacy_v6_replacement(class)`, so a
person is told to place a `silk.task` where the `SilkTaskNode` was.

Three classes share `silk.onnx_loader` — the loader itself and the two deprecated
one-role aliases (§15.1 rows 27–29), which a v7 graph spells with the loader's
`role` control.

## Adding a kind

The worked example is `silk.task` (§15.1 row 10): read `src/kinds/task.rs` and
`declarations/silk.task.json` before starting.

1. **The declaration**: `declarations/<kind>.json`, with `"format":
   "weave-declaration-2"`, `"kind": "silk.<name>"`, `"module": "silk-nodes"`,
   `"language": "rust"`, `"provider": "native"`, `"native_kernel": "silk.<name>"`,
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
3. **Register it**: add the `ENTRY` to `registry::KINDS`, in §15.1 row order — a
   test holds `KINDS` to `LEGACY_V6_CLASSES`' order, so `catalog()` reads like the
   plan — and add the class it replaces to `LEGACY_V6_CLASSES` if the set is new.
4. **Fixture it**: add the kind to one of `fixtures/v7/`'s graphs (their README
   says which shape each is), with the ports and the persisted controls its
   declaration has, and run `cargo test -p silk-nodes --test v7_fixtures`.
5. `cargo test -p silk-nodes && cargo fmt --all -- --check && cargo clippy
   --workspace --all-targets -- -D warnings && cargo xtask pins`.

`silk-gpui`'s body and control renderers are a separate step (`silk-gpui`, §16):
form **D** kinds need none, **R** and **C** kinds (§15.1's *Form* column) register
one there.

## The three counts

All **50 kinds** are registered (40 form D + 7 form C + 3 form R: §15.1 rows 1, 2
and 4 — `silk.agent`, `silk.orchestrator`, `silk.prompt`). 37 of them are §15.1's
rows; 13 are §20's new kinds (`silk.vram_manager` in M8 plus M-S10's 12 kinds:
`silk.okf_tools`, `silk.memory`, `silk.tool_loader`, `silk.sub_agent`,
`silk.graph_invoke`, `silk.map`, `silk.verify_gate`, `silk.human_gate`,
`silk.debate`, `silk.contract_net`, `silk.model_router`, and `silk.acp_agent`),
none of which replaces a V6 class, so each has no row in `LEGACY_V6_CLASSES`.
The three knowledge-graph kinds (`silk.knowledge_graph`, `silk.okf_ingest`,
`silk.okf_query`) moved to the `opticswolf/brocart` plugin. Every one of the
**40 V6 classes** has a replacement there (`SilkKnowledgeGraphNode` →
`brocart.knowledge_graph`; the rest are `silk.*` kinds). **Zero `widget_class`
controls** remain:
`git grep '"widget_class"' declarations/` is empty, and `tests/contract.rs` fails
if one comes back.

The three R kinds are the only ones that answer through
[`compute_or_detach`](#the-detached-run-seam): a run is minutes long, so it is
registered, spawned and finished rather than computed.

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

Every method is defaulted, so the thirty-six kinds that answer inside `compute`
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
`weave-contracts/contracts/weave-declaration/2.0-draft/declaration.schema.json`,
held to a SHA-256 by `tests/contract.rs` — and to `silk-wire`'s copy of the same
file, so a Weave revision is one digest change in both places (R3).

There is no JSON Schema validator in this workspace's lock file, so
`contract::violations` restates the schema's rules by hand (`additionalProperties:
false` for every object, the enums, the types, the one `x-<vendor>.<kind>`
pattern) and `tests/contract.rs` validates every registered kind against it. That
file also holds three v7 invariants: `declarations/` is exactly the registry (no
stray file, no missing kind), no declaration names a V6 widget class or
`meta.supersedes`, and every port datatype is a name Weave can resolve — its own
built-ins or one of `silk-wire`'s 23. The rest of R3's assurance is Weave's half:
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
