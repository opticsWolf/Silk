# `silk-nodes`

Silk's node kinds (SILK_RUST_PLAN §5.3, §15, §18; milestone **M-S9a**). Python's
`nodes/` is 16k lines, most of it Qt layout; what is left is four things per
kind, and this crate is those four:

| | what it is | where |
|---|---|---|
| **declaration** | what a kind *is*, as `weave-declaration-1` JSON (R3) | `declarations/<kind>.json` |
| **kernel** | what it *computes* (§15.2) | `src/kinds/<kind>.rs` |
| **validator** | what a *port* carries (§5.3) | `src/ports.rs` |
| **migration** | how a V6 save becomes this kind's state (§18) | `src/migrate/<kind>.rs` |

It does **not** depend on Weave. What crosses into Weave is JSON; `weave-silk`
parses each declaration with Weave's own `Declaration` type and wraps each kernel
in a `weave_core::Kernel` (§17.1). Nothing here renders: a renderer lives in
`silk-gpui` (§16).

```
contracts/weave-declaration-1.schema.json   a byte copy of Weave's schema (+ digest)
declarations/<kind>.json                    the declarations, one per kind
src/kernel.rs     SilkKernel, SilkCx, LiveSink, PortValues, Outputs, NodeError, ActionOutcome
src/sinks.rs      PrintSink (silk-cli), RecordingSink (tests)
src/ports.rs      validate(port_type, &Value) for all 23 port types
src/registry.rs   KindEntry, catalog(), §15.1's INVENTORY, the two ONNX aliases
src/kinds/        one module per kind: DECLARATION, ENTRY, the kernel
src/migrate/      one module per kind: the V6 widget_data table
src/contract.rs   the schema's rules, restated (no JSON Schema crate in the lock)
src/declaration.rs the readers, and the two checks the fixture harness makes
reference/v6/declarations/<Class>.json      Python Silk's own declaration per class
tests/            contract, every validator, the V6 fixture harness
```

`fixtures/v6/` — at the repository root, not here, because it is a repository-wide
fixture set — holds two real V6 `.weave` documents and `kinds/<Class>.json`, one
fresh-instance node document per kind. Its `README.md` records what was scrubbed
from the two hand-copied sessions.

## Adding a kind

The worked example is `silk.task` (§15.1 row 10): read `src/kinds/task.rs`,
`src/migrate/task.rs`, `declarations/silk.task.json` and
`tests/v6_fixtures.rs`'s `PENDING` before starting.

1. **The reference.** `crates/silk-nodes/reference/v6/declarations/<Class>.json`
   and `fixtures/v6/kinds/<Class>.json` already exist for all 40 classes (see
   *Re-running the export*). Read the first one: the ports, the controls, the
   defaults and the saved state are what the kind must keep.
2. **The declaration**: `declarations/<kind>.json`. Copy the V6 controls, drop
   `"label": null` (the schema says `label` is a string), use `BIDIRECTIONAL`
   where V6 wrote `INPUT` (the schema's `role` enum has no `INPUT`; Weave's engine
   treats the two alike), and add:
   * `"kind": "silk.<name>"`, `"module": "silk-nodes"`, `"language": "rust"`,
     `"provider": "native"`, `"source": "native"`, `"native_kernel": "silk.<name>"`;
   * `"meta": {"supersedes": ["<V6 class>"], …}` — the class a V6 graph saved;
   * `"state": {"api": <V6 node_state_api>}`. **Not** `signature`: that is the
     hash of Weave's own canonical state shape (`Declaration::signature()`,
     weave-lint's WL170) and is Weave's to record with `update_state_manifest`;
     a copy here would drift from it silently.
3. **The kernel**: `src/kinds/<kind>.rs` with `DECLARATION`, `ENTRY` and a `Send`
   struct implementing `SilkKernel`. `compute` takes `&PortValues` and
   `&mut SilkCx`, and returns `Outputs`; it may `cx.display/stream/progress/pulse`
   and nothing else. A kind that needs a pool, a ledger or a sidecar names it on
   a port and looks it up through `cx.runtime()` (§5) — never a socket or a
   handle of its own. Port a Python rule word for word where one exists
   (`inputs.text()` is Python's `text_input`).
4. **The migration**: `src/migrate/<kind>.rs` with a `TABLE` of every V6
   `widget_data` name the kind keeps — `(saved name, control name)`, identity
   pairs included. A name the table omits is **dropped**: V6 saved values for
   buttons, splitters and labels that are not controls, and guessing would put a
   stale value under a live control's name. A V6 port the kind drops or renames
   goes in the `KindEntry`'s `dropped_ports` / `renamed_ports` instead (the
   Agent's `inference_settings`, `stop`/`clear` → `run`).
5. **Register it**: add the `ENTRY` to `registry::KINDS`, in §15.1 row order —
   a test holds `KINDS` to `INVENTORY`'s order, so `catalog()` reads like the
   plan. A test holds its `supersedes` to §15.1's `INVENTORY` and to its own
   `meta.supersedes`, and `tests/contract.rs`'s
   `every_kind_mirrors_its_v6_class` holds its ports, controls and `meta` to the
   V6 reference. A deliberate difference goes in that file's
   `PARITY_EXCEPTIONS` as `(kind, what, why)`; a row that is no longer needed
   fails the test. One difference needs **no** row: a control whose `role`
   changed from `INPUT` to `BIDIRECTIONAL` alone, because the check does not
   compare `role` (the schema has no `INPUT`) — and a row for it fails, since a
   row whose check would pass is reported as no longer needed.
6. **Take the class off `PENDING`** in `tests/v6_fixtures.rs`, then run
   `cargo test -p silk-nodes --test v6_fixtures`. The rows it checks are: the
   migration, that every name the migration produced is a control of the
   declaration and every value is what that control or its port type carries, and
   that the V6 document's `[name, type]` ports agree with the declaration's.
7. `cargo test -p silk-nodes && cargo fmt --all -- --check && cargo clippy
   --workspace --all-targets -- -D warnings && cargo xtask pins`.

`silk-gpui`'s body and control renderers are a separate step (`silk-gpui`, §16):
form **D** kinds need none, **R** and **C** kinds (§15.1's *Form* column) register
one there.

## The `PENDING` rule

`tests/v6_fixtures.rs` iterates over **every** Silk node in `fixtures/v6`, solves
which kind it loads as (through §15.1's inventory — the `suite` field is not
reliable: one node in `silk_test_v01.json` has none), and:

* if the kind is written, checks it (migration, controls, ports) and fails on any
  disagreement;
* if it is not written yet, adds the class to the **pending** set.

The test then asserts that the pending set **equals `PENDING`, exactly**. So:

* a class whose kind is not written cannot be forgotten;
* writing a kind *forces* the list to shrink — leave the class in and the test
  fails with both lists printed;
* a fixture that stops being pending (its class renamed, say) fails the same way.

**`PENDING` is now empty (`&[]`), and that is the milestone.** M-S9a wrote the 28
form-D kinds, M-S9b Wave 1 the 7 form-C kinds and Wave 2 the last three — the
**R** rows of §15.1 (rows 1, 2 and 4: `SilkAgentNode`, `SilkOrchestratorNode`,
`SilkPromptNode`). So all **38 kinds are registered** (28 D + 7 C + 3 R) and every
one of the **40 V6 classes** migrates onto one of them: nothing is pending, and a
fixture whose class has no kind now fails the harness instead of being listed.

Two counts go with it. **Zero `widget_class` controls** remain — a `git grep` for
one over `declarations/` is empty, and the last three went with `silk.agent`,
`silk.orchestrator` and `silk.prompt`. And the three R kinds are the only ones that
answer through [`compute_or_detach`](#the-detached-run-seam): a run is minutes
long, so it is registered, spawned and finished rather than computed.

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

Every method is defaulted, so the thirty-five kinds that answer inside `compute`
are untouched: `compute_or_detach` is `compute` wrapped in `Done`. A kind that
detaches registers its run **before** it returns the token (so a Stop one
microsecond later still finds the control), forwards its events to
`SilkCx::detached_live`, and calls `finish` exactly once — including when it could
not resolve a model, which is the case that would otherwise be a stuck node.
`RecordingDetachedLive` (in `src/sinks.rs`) is the test double: it keeps every
`Frame` and hands the outcome back to `wait_outcome`, so `tests/form_r.rs` drives
the whole lifecycle with `silk_core::fake::FakeEngine` and no network.

## Re-running the export

`export_v6.py` writes the two generated trees — `reference/v6/declarations/` and
`fixtures/v6/kinds/` — from **Python Silk**, which needs Weave and Qt. Run it from
the Weave checkout root, with Weave's development environment:

```
.venv-dev/Scripts/python.exe <this worktree>/crates/silk-nodes/export_v6.py
```

It needs Weave's Python package, Python Silk under `weave/plugins/silk` and
PySide6 (it builds an offscreen `QApplication` and instantiates every class). Both
outputs are committed; regenerating is a deliberate act, and the script prints
what it wrote. Its guarantees:

* **stable**: each instance's uid is `uuid5` of the class name, so a regeneration
  is a diff only where something actually changed;
* **scrubbed**: the Weave checkout becomes `/fixtures/project`, the home
  directory `/fixtures/home`, as `fixtures/v6/README.md` describes for the two
  hand-copied sessions; a second pass reports any drive letter, `/home/`,
  `/Users/` or user name still in the text;
* **honest about failure**: a class that cannot be instantiated headless still
  gets its declaration, has its fixture skipped and is listed — and the run exits
  non-zero. In M-S9a all 40 exported, which is the whole inventory of Appendix B.

`declarations/<kind>.json` (the Rust declarations) is **hand-written**, not
exported: it is Silk's, in Weave's format, and `tests/contract.rs` holds it to the
V6 reference it supersedes (`every_kind_mirrors_its_v6_class`).

## The contract

`contracts/weave-declaration-1.schema.json` is a byte copy of Weave's
`weave-contracts/contracts/weave-declaration/1.0-draft/declaration.schema.json`,
held to a SHA-256 by `tests/contract.rs` — and to `silk-wire`'s copy of the same
file, so a Weave revision is one digest change in both places (R3).

There is no JSON Schema validator in this workspace's lock file, so
`contract::violations` restates the schema's rules by hand (`additionalProperties:
false` for every object, the enums, the types, the one `x-<vendor>.<kind>`
pattern) and `tests/contract.rs` validates every registered kind against it. The
rest of R3's assurance is Weave's half: `weave-silk` parses each declaration with
Weave's own `Declaration` type, so drift breaks CI in both repositories.

Two known differences between the schema and Python's own exporter, both reported
by `tests/contract.rs` rather than smoothed over:

* Python writes `"label": null` for a control with no label; the schema's `label`
  is `{"type": "string"}`;
* Python writes `"role": "INPUT"` for a control that backs an input port; the
  schema's `role` enum is `BIDIRECTIONAL | INTERNAL | DISPLAY | ACTION`.

Silk's own declarations are written to conform (omit a null label, use
`BIDIRECTIONAL`); the V6 reference files keep what Python wrote, because they are
reference material.

### The standard controls

A control V6 built from one of the five stock widget classes declares the
schema's own kind for it, and not `widget`: a `PathPickerWidget` or a
`PathHistoryPicker` is a `path` (with the picker's `mode`, its `filters`, and —
for the picker that remembers recent paths — a `history` size), a `SyncButton` is
an `action` (its `text` the declaration's, its click `on_action`'s), a `QSlider`
is an `int` with that slider's range and step, and a `_SharedCombo` a `choice`.
`git grep '"widget_class"' declarations/` is therefore **empty**: the last `widget_class` controls
(`silk.ensemble`'s and `silk.inference_settings`'s `PresetBarWidget` /
`BandsTableWidget`, and the three `SyncToolButton`s of `silk.prompt`) were
converted in M-S9b's form C and R waves, and no declaration in this crate names a
widget class any more.

Two numbers in that mapping are the declaration's to state rather than Python's
to hand over. A slider whose top Python read off the machine (the thread count)
declares the ceiling its own spin box holds. A history picker's `history` is one
size for every picker here, because `PathHistoryPicker.MAX_HISTORY` lives in
Weave's `weave.widgets` and not in this checkout: the declaration states how many
recent paths a picker shows, and ten is this repository's convention rather than
a copy of a constant it cannot see.

## Not here

No renderer (`silk-gpui`), no runtime manager (`silk-runtime`), no Weave types.
`silk-nodes` reaches none of `ort`, `lbug`, `pyo3`, `rusqlite` or Qt, and
`cargo xtask pins` now checks that alongside `silk-runtime` (§3.3 invariant 2).
