# Parity fixtures

[`scenarios.json`](scenarios.json) holds **42 scenarios** and
[`recorded.json`](recorded.json) the event stream Python Silk's `AgentLoop`
produced for each of them. Both are **frozen golden contracts**:
[`../parity.rs`](../parity.rs) drives the Rust loop from the same spec and
holds it to the recorded stream, and neither file changes without a deliberate
parity decision.

No Python recorder is required to run them. `cargo test -p silk-core --test
parity` reads the two files from this folder, so the suite runs on a machine
with no interpreter, no Weave framework and no `llama.cpp`.

## The two files

| File | What it is |
|---|---|
| `scenarios.json` | 42 scenarios: the scripted engine replies, the tool results, and the compactor and limit settings the run is given. |
| `recorded.json` | 42 streams: the events Python's `AgentLoop` emitted for each scenario, keyed by scenario name. |

`record.py` is the recorder that wrote `recorded.json`. It is kept for
provenance only: it imports Python Silk's `silk.functions`, which this
repository no longer carries (tag `v0.1-python-archive` holds the last commit
that does), so it does not run from here.

## What is allowed to differ

The comparison normalises what is meant to differ between the two loops, and
nothing else:

- ids and timings (`call_id`, `ts`, `tps`, `elapsed_s`), `model`, and the cap
  figures on `usage_limit`, which Python leaves at 0;
- the events only Rust emits: `model.request`, `model.response`,
  `run.finished`, `tool.denied`, `prefix.changed`, `cost.update`;
- fields only Rust carries: Python's keys are compared, Rust's extras are not;
- `run.result` after a model error, where Rust always says how the run ended
  (G13) and Python ends a failed run with the error alone;
- a scenario's `deviations`, each `[event type, field, Rust's value, why]`:
  Python's value for that field is replaced by Rust's before comparing, so the
  rest of the event is still held to Python's.

## Changing a scenario

A scenario is a contract, so adding one needs a stream Python produced for it
— which today means working from tag `v0.1-python-archive`. New Rust behaviour
belongs in a normal test; this suite exists to guard the port, not to grow
coverage. The `matched >= 40` assertion in `../parity.rs` is Phase 3's floor,
not the expected count: every scenario has a recorded stream, and one that
stops matching fails the test on the failure list before the count is reached.
