# Open Topics & Identified Gaps

> **Archived (Python era).** This describes Silk's retired Python implementation; the code it cites is on tag `v0.1-python-archive`. See [the archive index](README.md).

A living inventory of known gaps and undecided design questions in Silk.
Every entry cites the code that establishes it, so each item can be
verified against the source in seconds.

**Relationship to the design spec.** Design *decisions* now live in
[DESIGN_SPEC_DRAFT.md](../DESIGN_SPEC_DRAFT.md). This file tracks what is not
yet **built** and what is still **undecided**. An entry whose design question
the spec has answered carries a **Decided** line citing its D-number and
stays only until the code lands.

**Last audited:** 2026-09-03 — register reconciled against the code:
G1 and G8 closed with the work below them, G4 recorded as long since
done, and G3's duplicated heading demoted to the "as first written"
subsection it always was. Still open:
G6 (pool recovery, supervisor out of scope),
G15/D47 (blocked on a live-backend measurement, §22 q1b), G20 (the Weave
contract). G21 keeps only its inherent residue: both halves are built
(`import_reach.py`, `mcp_reach.py`), and what stays is that a heuristic
over someone else's tool names cannot promise completeness.

**2026-09-18.** D45's remote half is built -- a **Model Endpoint** node
emits the same handle the GGUF Loader does, so a hosted or
separately-run model wires anywhere the loader wires (D86). The port
that carried it was renamed `gguf_model` -> `model_handle`, without a
migration by decision: a graph saved before the rename loses that one
wire. G15's measurement is now runnable against a *remote* backend as
well, which does not unblock it -- the numbers are still someone's to
produce -- but removes "I have no second backend" as a reason it cannot
be run.

**2026-09-19.** The model layer learned what to do when a request fails.
Three decisions, built in order, each of which turned out to close a
latent hole rather than add a feature: **D87** retries a transient
verdict `classify_model_error` had been computing and discarding since
D40 (a 429 used to end a run); **D88** makes spend a fifth ceiling in
`UsageLimits`, with prices read off `/models` at connect time and a run
that sets an unmeasurable cap refused before its first request; **D89**
lets a handle name its successor, so a terminal failure walks to the next
model instead of ending the run. A **Model Fallback** node draws that
chain on the canvas.

**D90** closes the half D88 left open. Spend is now recorded as well as
enforced: `~/.weave/silk/spend.jsonl`, one line per run, attributed per
model so a run that fell back says which model owns which part of the
bill. It writes only when a price was quoted, so a purely local user
never acquires a file -- which is how it manages to have no checkbox.
Building it corrected D88's own guess about where the reporting belongs:
the Agent node registers hooks on `toolset.hooks`, so `after_model_response`
does not exist for a toolless chat run, and a ledger that skips those is
a ledger that lies by omission. The record is taken from the engine at
run end instead.

Legend:

- **GAP** — the machinery exists (or is declared) but the implementation
  is missing or partial.
- **TOPIC** — works as-is, but a design decision is pending.
- **Decided** — the design question is settled in the spec; only the
  implementation is outstanding.

The standing rule is *delete an item when it is resolved; the commit history
is the archive*. Three resolved topics (T1, T4, T8) are kept as one-line
stubs instead, because the spec and other entries link to their anchors.

## Identified gaps

### G1. The `requires_approval` gate is a no-op — CLOSED

**Closed (2026-09-03).** The flag now carries its own gate.
`functions/approval_floor.py` is a `wrap_tool_execute` middleware that
asks whenever a tool was registered `requires_approval=True`, whatever
the tool policy says, and `ToolBox.register` installs it on the first
such registration -- so declaring the flag is the whole of what a tool
author has to do. `_safe_execute`, where the TODO below used to sit,
keeps the fail-closed half: a flagged tool in a toolbox with no floor at
all is refused rather than run, which covers the tools a capability
writes straight into `ToolBox.tools`.

A grant may still pre-authorise a flagged call -- that is the difference
from the load floor (D77), where no grant may cross the process-authority
boundary. `requires_approval` is a tool author asking for a human, not
that boundary.

This was not only a stale TODO. D73 registers `remove_node` and
`disconnect` with the flag and says "the approval gate already covers
them -- no new approval machinery"; in fact the policy gate exists only
when a Role or hook config configures one, and then sees only the tools
that policy named, so in any graph without a tool policy the two
destructive graph-authoring verbs ran unasked. Closing this found a
second live bug behind it: `emit_middleware` handed the rest of the chain
no kwargs when a middleware wrote the ordinary `await handler()`, so a
pass-through disabled every gate behind it -- including the policy gate
deferring to the load floor. Both are fixed and pinned
(`tests/test_silk_approval_floor.py`).

*Original text follows for the record.*

#### G1, as first written

`ToolBox._safe_execute` contains the entire gate — it is a `pass`:

```python
# Check requires_approval
if meta.get("requires_approval"):
    # TODO: Check approval status (stored in session or context)
    # For now, skip approval check if not implemented
    pass
```

(`functions/tool_box.py:697`.) Everything *around* the gate is built — the
`ToolMeta.requires_approval` field, the `approval_required(...)` ToolSet
operation, the registration `meta` key — but a tool registered with
`requires_approval=True` executes unchecked.

**Decided:** spec §7 (D30–D35), closing **T1**. The in-code TODO's premise
("stored in session or context") is rejected: there is **no** approval-state
store. The gate emits a request on the run's stream, blocks the call, and
resolves it inside the same live run (D30). Sign-off and tool approval become
one hook (D31); the parked-state machinery is deleted, not migrated (D31–D33).
The only persistence is durable per-tool grants at `~/.weave/silk/grants.json`,
keyed by resolved project root, allow-only (D34, D35).

**Remaining (implementation, spec Phase 2):** one decision seam carrying
correlation, cancel-before-wake ordering, timeout, and a policy snapshot
(D38); the gate forced outermost as a monotonic guard, since
`attach_catalog_hooks` currently registers catalog middleware *before*
`attach_signoff_gate` and `emit_middleware` runs first-registered-outermost
(D37, spec I10); `PRAGMA user_version` on the plan store (D39); and the
race catalog that makes any of it testable (D42). The no-answerer question is
**closed** — D36 makes every missing-answer path (no consumer wired,
transport raises, timeout, gated subagent) deny. Still open: the grant record
schema and the revocation surface.

### G2. The BM25 tool-search strategy is a keyword alias — CLOSED

`ToolSearch._bm25_search` is documented as "a placeholder for now" and
delegates to `_keyword_search` (`functions/tool_search.py`,
`# TODO: Implement BM25 search`). Selecting the `bm25` strategy today
returns exactly the same results as `keywords`.

**Re-scoped by spec §6.** This was cosmetic while nothing model-facing
called the search index. Under D4 (`search_tools`) discovery becomes the
primary path into context, so ranking quality is load-bearing. The decision
is binary and still open: implement BM25, or drop the strategy from the
public surface. The spec parks it under "Later", which is only tenable if
discovery ships with `keywords` and the `bm25` option is hidden until real.

**New option (2026-08-31):** spec §17 brings `macrame-db` in reach, whose
`keyword_search` (FTS5) and `hybrid_search` (FTS5 + DiskANN, RRF) are real
ranked search. The binary choice gains a third arm: delegate tool search to
the ledger where present, keeping `keywords` as the no-ledger fallback.

**Closed 2026-09-02 by the first arm.** `_bm25_search` is Okapi BM25 over
tool names and descriptions (`k1 = 1.5`, `b = 0.75`), with identifier-aware
tokenization so `read_file` matches "read a file". The idf factor is what
was actually missing: in a tool corpus the common words are common to
almost every tool and must count for almost nothing. `keywords` stays the
default and the fallback. The third arm is not foreclosed — a ledger-backed
strategy would slot in beside these as another `strategy` value — but it is
no longer needed to make discovery honest.

### G3. 11 of the 19 hook events are defined but never emitted — *closed*

**Closed (2026-09-02).** `functions/hooks.py` now declares 16 constants and
every one of them fires; `UNWIRED_EVENTS` is empty. The `*_ERROR` family
and `HOOK_AFTER_MODEL_REQUEST` were wired by D15, and §22 q2 finished the
job: `HOOK_WRAP_TOOL_VALIDATE` is honoured in
`ToolBox.execute_tool_calls_async` (a middleware may re-supply `raw_args`
to repair a mistake, or raise to refuse the call), and
`HOOK_WRAP_MODEL_REQUEST`, `HOOK_WRAP_OUTPUT_VALIDATE`,
`HOOK_WRAP_OUTPUT_PROCESS` and `HOOK_WRAP_RUN_EVENT_STREAM` are deleted —
they lived in `agent_loop.py`'s sync generator and streaming paths, which
async middleware cannot express, and the last of them had shipped as a stub
that accepted registrations and ignored them.

The problem this entry recorded was that a hook could register cleanly and
then silently never fire. It cannot now: an unknown name raises
`UnwiredHookEvent`, and there is no longer any known-but-dead name to hit.

*Original text follows for the record.*

#### G3, as first written

`functions/hooks.py` declares 19 event constants; only 8 are actually
fired (see the wiring table in [the tool system section](architecture/08-tool-system.md#hooks-and-middleware)).
Never emitted: `HOOK_AFTER_MODEL_REQUEST`, `HOOK_WRAP_MODEL_REQUEST`,
`HOOK_ON_MODEL_REQUEST_ERROR`, `HOOK_WRAP_TOOL_VALIDATE`,
`HOOK_ON_TOOL_VALIDATE_ERROR`, `HOOK_ON_TOOL_EXECUTE_ERROR`,
`HOOK_WRAP_OUTPUT_VALIDATE`, `HOOK_ON_OUTPUT_VALIDATE_ERROR`,
`HOOK_WRAP_OUTPUT_PROCESS`, `HOOK_ON_OUTPUT_PROCESS_ERROR`,
`HOOK_WRAP_RUN_EVENT_STREAM`.

Two consequences:

- The `*_ERROR` family means hooks cannot react to model-request failures
  or to validation/execution failures — those only appear as stream
  events (`EventError`).
- Role/capability hook maps accept any event name, so a hook registered on
  a reserved event registers cleanly and then *silently never fires*.

Related: the loop calls `output_validator.validate_with_reflection(...)`
directly (no `HOOK_WRAP_OUTPUT_VALIDATE` in between) and `_parse_args`
calls `model_validate_json` directly (no `HOOK_WRAP_TOOL_VALIDATE`), so
middleware currently cannot observe or intervene in either phase.

**Decided (partly):** spec §8 (D15) — wire the five `*_ERROR` events plus
`HOOK_AFTER_MODEL_REQUEST`, and make registration on a still-unwired event
fail loudly instead of registering silently. The five `WRAP_*` events are
explicitly **not** pruned pending review; their disposition is **T2**.

### G4. No test suite — CLOSED

**Closed.** `tests/` holds the suite the entry asked for, run as
`python -m pytest tests -q` from the Weave root; every unit of work in
this spec lands with the tests that pin it, and the invariant fixtures
D27 asked for are in `tests/test_silk_invariants.py`.

*Update 2026-09-09 — the suite split.* The runtime half moved into this
repo: 44 test files + `silk_invariant_catalog.py` now live in `tests/`
here, run as `python -m pytest tests -q` from the *silk* root. Imports
resolve to this checkout through `tests/conftest.py` (the repo root is
installed as the package `silk`, dir-name-independently) — never through
`weave.plugins.silk`, so the suite always tests this checkout and a
standalone clone runs it. The 13 seam tests that drive a real `Canvas`,
`weave.registry` or the Weave shutdown registry stayed in Weave's
`tests/`: they pin the Weave↔Silk contract and rely on Weave's conftest
Qt teardown barrier. The move also surfaced a real bug: five
`functions/tools/` modules self-imported through the host package
(`from weave.plugins.silk.functions... import`), which silently bound
to whatever checkout the path resolved to — they are relative now
(`from ..ledger import`), and the source-introspection test pins the
relative form.

*Original text follows for the record.*

#### G4, as first written

There are no tests in the repository (no `tests/`, no `test_*.py` files).
The runtime is explicitly headless-testable (design rule: no Qt in
`functions/`), so nothing blocks adding them. Highest-value first targets:
the `AgentLoop` generator contract (rounds, reflection, usage limits,
`HOOK_AFTER_RUN` exactly-once), the ToolBox execution path (role gate,
structured errors, timeouts, sequential-vs-parallel), `SqliteTaskStore`
concurrency (revision conflicts → `Conflict`), and the orchestrator
guards (depth / cycle / unknown worker).

**Decided:** spec §14 (D27) and Phase 1 item 1 — encode the five existing
invariants plus the spec's I6–I9 as executable fixture data, one record per
invariant and violation class, **before** the implementation lands. This is
the main risk control for a change of the spec's size. Note the spec does
*not* ask for characterization fixtures on the sign-off park path: that path
is deleted (D31), not refactored, so pinning it would be wasted work.

### G5. Runtime dependencies are declared nowhere — CLOSED

`pyproject.toml` has no `[project]` table: the repo is designed to run in
place as a Weave submodule, so runtime dependencies (PySide6,
`llama-cpp-python[server]`, optional `mordant`) are neither declared nor
version-pinned anywhere. A standalone clone cannot `pip install` Silk, and
there is no declared floor for the `llama_cpp` server API the pool's HTTP
client depends on. (There is a runtime probe:
`server_missing_deps_message()` tells you what to install if the server
extra is missing.)

**CLOSED (2026-09-02)** — `pyproject.toml` now carries a `[project]`
table: a runtime floor (PySide6, pydantic) and four named extras —
`inference` (`llama-cpp-python[server]`), `render` (`mordant`), `mcp`, and
`ledger` (`macrame-db`, Silk's first binary dependency, forced by D66).
The repo still runs in place as a Weave submodule and there is no build
backend, so `pip install .` is still not the supported path; what changed
is that "install the extra" is now actionable advice with a name and a
version, which is what the runtime probes have been telling people to do
without saying which package.

*Update 2026-09-09.* The `ledger` extra's floor is now `macrame-db>=0.16`:
macrame 0.13.2 (W7.1, D-174) split the traversal `as_of` kwarg into the
bitemporal pair and `ledger.py::_when` names both halves. A `test` extra
(`pytest`) was added when the runtime suite moved into this repo (see G4).

### G6. The model pool has no recovery when the server dies

`GGUFModelPool` spawns one `llama_cpp.server` subprocess and waits for it
to become ready at startup (raising with a log tail on failure). After
that there is no liveness check: if the server process dies mid-run, the
in-flight request fails (the loop turns it into an `EventError`) and
nothing restarts the pool. `cleanup()` exists; there is no supervisor.

**Escalated by spec D24.** Compaction's second trigger reacts to
`EventError(context="stream_response")`, which is also what a dead server
produces — so without classification, a crash would be answered by spending a
summarization request against the corpse and retrying. Spec D40 makes a
model-request error classifier (overflow vs retryable vs terminal, the shape
pi uses) a **precondition of D24**. Silk has the tool-side half already
(`is_retryable_tool_error` in `functions/reflection.py`) and nothing for model
requests. The classifier is also what a future supervisor would key off; the
restart itself stays out of scope.

### G7. `EventUsageLimit` cannot tell which cap fired — CLOSED

**Closed 2026-09-03.** The gates no longer share a `try`, so `limit_type`
names the cap that actually refused (`request`, `input_tokens`,
`output_tokens`, `tool_calls`). `EventUsageLimit` also gained `scope`:
with nested budgets (D26) both this agent's own ceiling and the fan-out's
shared one can stop the same request, and `UsageLimitExceeded` now carries
which — `SubBudget` re-labels every refusal it catches from its parent as
`shared`, on the check path and on the reserve path after the refund. *This
worker asked for too much* and *the fan-out is spent* are different things
to do about. The gap statement is kept below as the record.

> The request-count and input-token gates share one `try`, and a breach of
> either yields `EventUsageLimit(limit_type="request")` followed by an
> `EventError` (`functions/agent_loop.py`). The only distinguishing signal is
> the error message text. (Related: `count_prompt_tokens()` is a
> best-effort estimate, so the input-token gate itself is approximate.)

### G8. Stops are not honoured mid-tool-batch — CLOSED

**Closed (2026-09-03).** Both halves are built, and they are different
mechanisms because the two blocks are different things.

The *deliberate* block -- the approval gate waiting on a human -- is
cancelled through the seam directly: `SilkAgentNode.cancel_compute`
calls `seam.cancel(...)` before the base implementation, every waiter
denies with `CAUSE_CANCELLED`, and the run unwinds. That is D38/D49's
ordering rule doing its job, and it is what made this a correctness
requirement rather than a latency annoyance.

The *incidental* block -- a batch of ordinary tool calls -- is honoured
between calls: `AgentLoop` binds `engine.stop_requested` to the ToolBox
for the length of the run (`bind_stop`, cleared in the same `finally`
that emits `after_run`, because a ToolBox outlives any one run), and
`execute_tool_calls_async` starts nothing further once it is set. A
sequential queue is checked per call, which is the case the entry names.
Every skipped call still returns a result -- a batch that answers three
of four calls leaves the next request's message list malformed -- and
that result is deliberately *not* an error: a stop is the user's
decision, not something to nudge the model into retrying.

What is still true, and is not a gap: a call **already running** runs to
completion, bounded only by its registration `timeout`. Per-call
cancellation would mean cancelling arbitrary third-party code mid-write,
which is a much larger promise than Silk can keep for an MCP tool or a
subprocess toolchain. The stop is honoured at the boundaries there are.

Tests: `tests/test_silk_stop_mid_batch.py`,
`tests/test_silk_decision_seam.py`.

*Original text follows for the record.*

#### G8, as first written

`stop_requested()` is checked between rounds and at token boundaries
inside the engine. A tool batch already in flight runs to completion;
there is no per-call cancellation (the `asyncio.wait_for` wrappers are
timeout-only). For long-running tools, the registration `timeout` is the
only bound.

**Sharpened by D30.** The inline approval gate introduces a *deliberate*
block inside a tool batch, of unbounded duration, waiting on a human. The
consumer loop that polls `is_compute_cancelled()` (`nodes/agent.py:477`) is
inside a single `next()` call while that happens and cannot run — so Stop
must reach the blocked waiter directly, or Stop will not stop a run sitting
on an approval prompt. What was a latency annoyance becomes a correctness
requirement of the gate. D38 adds the ordering rule that makes it decidable:
the cancellation reason is recorded *before* the waiter is woken, so Stop,
the timeout and a real approval never arrive as one indistinguishable
wakeup. D49 names the object that owns this (`DecisionSeam`, run-scoped) and
generalises the ordering to all four wake causes: write the outcome under the
lock, then set the event. Stop calls `cancel()` on it **directly** — routing
Stop through the consumer loop cannot work, because that loop is not running
while the gate blocks.

### G9. Type coverage is scoped to `functions/` — CLOSED

mypy was configured with `files = ["functions"]` — deliberate staged
adoption per the `pyproject.toml` comment ("widen `files` as more modules
gain types"). `nodes/` was untyped. Tracked here so the intentional gap
didn't become an accidental one. **Closed 2026-09-03**: `files` is now
`["functions", "nodes"]` and the whole scope reports clean.

**The scope is clean as of 2026-09-03**, which it had never actually
been: `functions/` reported 209 errors. 136 of them were one missing
line — pydantic's mypy plugin was not enabled, so every `Field(None, …)`
default read as a *required* argument — and enabling it left 72 real
findings, now zero. Two were live bugs rather than annotation slop, and
both sat in error paths where nothing would have noticed:

- All four error-family hooks (`on_model_request_error` and its three
  siblings, D15) iterated the registry and **called the `HookEntry`
  record** instead of its `.callback`, so every recover-or-propagate
  handler raised `TypeError` from inside the handler that exists to
  recover. Covered now by `tests/test_silk_hook_error_family.py`.
- `MCPTransport.__aexit__` called `Process.wait(timeout=5)`, which takes
  no such argument; the `TypeError` was not caught by the
  `except asyncio.TimeoutError` beside it, so a server that ignored
  `terminate` was never killed and the context exit raised instead.

**The `nodes/` half followed on 2026-09-03**, and it repeated the
`functions/` shape exactly: of 313 errors, 273 were one missing
declaration. Weave types `_widget_core` as `WidgetCoreLike` — the subset
the *dataflow engine* relies on — while a node uses the widget-facing
whole it is actually handed. Declaring `_widget_core: WidgetCore` on each
node class left 40; two Weave-side annotations (below) left 19; and the
rest were real. Three were live bugs, again all in paths nobody exercises
often:

- `SilkAgentNode._cleanup_after_worker` and `GGUFLNode._cleanup_after_worker`
  both overrode the base with **no `skip_results` parameter**. Weave calls
  it as `_cleanup_after_worker(skip_results=True)` when a result arrives
  for a cancelled or disabled node, so the cleanup path raised `TypeError`
  on exactly the runs that were already going wrong.
- `SilkTaskHubNode._rescan` called `self.execute()`. `execute` is
  `ManualNode`'s slot; the hub is a plain `ThreadedNode`, so the rescan
  button raised `AttributeError` instead of rescanning. It is
  `set_dirty("rescan")` now.
- Graph authoring wrote and read `node.title`, an attribute Weave never
  renders: the header shows `node.name` when there is one and its own
  text otherwise, and `NodeTitleCommand` writes both. Every agent-placed
  node was titleless on the canvas while `place_node` reported the title
  it had asked for. `graph_author.node_title` / `set_node_title` now do
  what the canvas does, called *before* the placement snapshot so undo
  keeps the title. Covered by `tests/test_silk_node_titles.py`.

Two of the findings were Weave's, not Silk's, and were fixed in Weave
because both were annotations contradicting the runtime:
`registry.NodeCls` named `ActiveNode | ManualNode` where registration is
duck-typed over `BaseControlNode` — rejecting the whole `ThreadedNode`
family at type-check time while accepting it at runtime — and
`register_node` is now generic, so a decorated class keeps its own type
instead of being erased to the alias.

### G10. `EventStart.system_prompt` is never set — *closed*

**Closed (2026-09-02)** by §22 q3, and the answer was neither of the two
on offer. The field is now populated — `AgentLoop.system_prompt()` reads
it off the engine, optional on the protocol like `context_length()` — so a
viewer or hook in the same process can show a run its own instructions.
But it does not travel the `events` port: `to_wire` drops it as content
and derives `system_prompt_chars`, exactly as it does for a tool result.
Dropping the field entirely would have thrown away the useful half;
shipping the text on the wire would have put the graph author's prompt
into every log that tails the port.

### G11. `OpenAIClientMock` is the production client — CLOSED

**Closed 2026-09-03.** Renamed `OpenAICompatClient`, and given the header
that was the actual blocker. The rest of the entry is kept as the record.

The name said "Mock", but `GGUFModelPool` instantiated it as its live
HTTP client (`functions/model_pool.py`).

It is also the whole client surface — `create_chat_completion`, `tokenize`,
`reset` — built from a bare `base_url`, which makes it the natural adapter
for a remote OpenAI-compatible backend (litellm, vLLM, hosted). Two things
blocked that: it sent only `Content-Type` (`model_pool.py:128`), so **no
API key could be passed**, and `tokenize` is a `len // 4` approximation
(`:171`) that a remote backend has no way to improve. Decided: spec **D45**;
the key follows D22 (a credential *name*, resolved at connect time).

The key half is **built**: the client takes a credential name, resolves it
once at construction through `functions/credentials.py` — the D22 resolver,
moved out of `mcp_session` so that MCP servers and model backends share one
rule rather than one each — and raises on a name nobody has set, where the
cause is still legible. The embedder reuses those headers via `pool.client`.
`tokenize` stays an approximation, and stays deliberate: nothing checks out
a client purely to count, so an exact round-trip would be wasted. What is
left is D45's own scope — N named backends behind `checkout()`.

### G12. No version metadata — CLOSED

**Closed 2026-09-03** by `functions/version.py`: `__version__` (kept in
step with `pyproject.toml` by a test, since Silk is never installed and
has no package metadata to read back) and `commit()`, which reads the
checkout's HEAD out of the files git writes — `.git` as a *file* holding
`gitdir:`, because Silk is a submodule; a detached HEAD; a packed ref.
No subprocess: this is imported during a graph load, and a source tree
with no `.git` must still import, so "no commit" is an ordinary answer.
`weave.plugins.silk` logs `version_string()` once at import, so a log
carrying a Silk problem carries which Silk had it.

The gap: the package had no `__version__` (or equivalent), so a running
graph could not report which Silk commit it was running — only the
submodule pin in the Weave checkout could.

### G13. The `max_rounds` error is silently dropped by every consumer — CLOSED

**Closed 2026-09-03.** `EventRunResult.outcome` had been declared and set
for a while; what was missing was anyone reading it. Both consumers now do:
`functions/subagent.py` returns `SubagentResult(ok=False, error=…)` for any
outcome other than `completed`, carrying the partial text so an orchestrator
can both use it and see that it is partial; `nodes/agent.py` sets
`_last_run_ok` from the outcome and shows `Ended: <outcome>` rather than
"Done.". Two corrections fell out of wiring it up:

- A budget breach used to `return` after the limit and error events, so the
  run produced **no `EventRunResult` at all** and `usage_limited` was never
  once set. `AgentLoop._stopped_by_budget` now ends such a run properly,
  with `finish_reason="usage_limit"`, the usage snapshot, and the text
  produced so far — a cap should limit a run, not delete its answer.
- A stop arriving while the model's *final* answer was in flight marked the
  run `stopped`. With consumers keying off the outcome that turned a
  delivered answer into a failure. `stopped` is now set only when there was
  work left — tool calls the model asked for that will not run.

The gap statement is kept below as the record.


When the round budget is exhausted, the loop yields
`EventError(context="agent_loop", recoverable=True)`
(`functions/agent_loop.py`, the `for/else` on the rounds loop) **and then
still yields `EventFinalResult` + `EventRunResult`** with the last round's
text. Both consumers guard with `if run_error and not final_text:` before
surfacing an error (`nodes/agent.py`, `functions/subagent.py`), so such a
run reports a normal finish (status "Done." / `SubagentResult(ok=True)`)
and the error event vanishes. Related: `recoverable` is declared and set,
but no consumer reads it — today it is a dead field.

**Decided:** spec §5 (D2) and Phase 1 item 3 — add
`outcome: completed | stopped | usage_limited | error` to `EventRunResult`,
set at the loop's exit classes, and have consumers key off `outcome` rather
than off the presence of a final text. One field, four assignments; it also
makes a user-stopped run distinguishable from a finished one, and it is a
precondition for telling a compacted run from a clean one (G14(e)).

### G14. Compaction is not implemented (required mechanism) — CLOSED

**Closed 2026-09-02** by `functions/compaction.py`,
`GraphEngine.replace_history_prefix` / `.sibling`, and the optional
`compactor` on `AgentLoop` (Phase 2 item 6). The gap statement below is kept
as the record of what was missing and why; the checklist now carries where
each piece landed.

**Revised 2026-11-02** after a read of pi's compaction
(`earendil-works/pi`, `packages/coding-agent/src/core/compaction/`). Two
defects fixed: a run's second compaction re-summarized the first summary as
an ordinary turn, clipped to 2,000 characters (head and tail kept, middle
lost), and native `tool_calls` were never rendered, so the summarizer saw
results without the calls that produced them. Adopted alongside: a summary
in fixed sections with an update prompt for later compactions; a tail sized
as a share of the window (30 %) instead of 8 turns; read/modified file
lists recorded from tool calls by code; a summary cut off by `length` or a
missing finish reason is rejected; a `length` finish short of the token cap
counts as an overflow (once per run, like D40's retry); `compact_now()`
with a one-off focus. Configuration lives on the ToolBox, beside its peers:
the `auto_compact` catalog hook (on by default; tail share, reserve,
hysteresis, minimum drop, standing focus) decides whether the context may
trigger compaction, and the `compact_context` tool (T8 option B, now built)
lets the model ask for one, with a focus, whether or not the hook is
ticked -- the same split as `remember` / `recall`. ToolBox state api 4
ticks the hook in older saves, so they keep compacting. Kept where Silk was already ahead:
hysteresis, the minimum worth dropping, the window-relative reserve, no
compaction on an unknown window, and D41's prefill accounting. Not built:
a canvas button for `compact_now()` (the Agent node has no seam for an
out-of-run request yet).

The declaration here was the requirement, not the code — unlike G1–G13
(machinery declared, implementation missing), compaction was not declared
anywhere in the codebase; it was entirely absent. The requirement is on
record: decision 2026-07-25 — long-running runs are a product goal, so
compaction **will be needed as a mechanism**.

**Verified facts.** `GraphEngine.history` is a plain append-only list
(`graph_engine.py:52/93/134`); the `AgentEngine` protocol exposes
`append_message`, `count_prompt_tokens`, `stream_response`
(`protocols.py:19-56`) but **no** rewrite/drop/summarize operation; tool
results are fed back verbatim through the transport; the only
prompt-growth guard is the pre-request gate at `agent_loop.py:166`, which
*fails* the run rather than shrinking it — and per G13 even that failure
is swallowed by consumers. Nothing summarizes, prunes, or spills.

**Decided:** spec §12 (D24, D25) — **T8 option C in full, with option A
alongside**. Pressure trigger at the `agent_loop.py:166` seam against a
`GGUFMeta.context_length` denominator, plus a compact-once-and-retry on a
backend `n_ctx` overflow arriving as `EventError(context="stream_response")`;
the agent's own model and pool session does the summarizing (no second
resident model). Cuts land on whole-round boundaries (spec I9). A failed
compaction degrades to no compaction and never kills a run.

**What is missing (implementation checklist):**

| # | Piece | Status |
|---|---|---|
| (a) | Engine operation to replace the model-visible history prefix | **done** — `GraphEngine.replace_history_prefix`; the summary is produced first and swapped in only if it arrived, and the operation itself refuses a cut that would orphan a tool result (I9) |
| (b) | Compactor seam in the loop | **done** — optional `compactor` on `AgentLoop`, like the existing optional `output_validator`; without one the loop behaves exactly as before |
| (c) | Context-budget number at loop level | **done** in Phase 1 (`AgentLoop.context_length`), and it is the denominator the trigger uses. An engine that does not report one is never compacted rather than compacted on a guess |
| (d) | Event type for compaction | **done** — `EventCompaction`, content-free; the dropped transcript goes to a file and the event carries `summary_ref` |
| (e) | Observability preconditions | G13 landed in Phase 1. **T7 (durable sink) is still undecided** — with a `SpillWriter` the compactor archives the dropped range under `.silk/spill/`, which covers debugging without deciding T7 |
| (f) | Prefill accounting | **done** — `EventCompaction.prefill_tokens` carries both halves of D41's double prefill (the summarization request plus the rebuilt context) |
| (g) | Error classification | **done** — `functions/model_errors.py` (Phase 1); the loop retries only `kind == "overflow"`, at most once per run |

**Option A is not merely the cheap first step — it is the cache-safe one.**
Spill rewrites a tool result *before* it is appended, so history stays
append-only and the KV prefix survives. Summarization rewrites the head and
destroys it (**G15**). That reorders the two: spill should carry as much load
as it can before compaction is triggered at all.

**Still true after the close.** Setting `UsageLimits.input_tokens` alongside
a raised `max_rounds` remains the right habit: compaction answers the context
window, not the budget, and the two caps protect different things. The spill
directory's cleanup policy is settled (§22 q4): `sweep()` runs when the
hook attaches, by age then total size, over the writer's own names only.
Compaction archives into the same directory and is covered by the same
sweep, which is the point of there being one place.

### G15. Prompt-prefix reuse is unconfigured and unmeasured — CLOSED 2026-09-19

The machinery exists in the runtime and Silk neither configures nor observes
it. Verified against the installed llama-cpp-python 0.3.34:

- `Llama.generate` (`llama_cpp/llama.py`) scans for the longest common prefix
  between the incoming tokens and `self._input_ids`, calls
  `kv_cache_seq_rm(-1, reuse_prefix, -1)`, and evaluates **only the suffix**.
  So prefix reuse is real and automatic.
- But there is **one resident context per instance**, not one per
  conversation: `_input_ids` holds whichever prompt was evaluated last. Reuse
  therefore survives only *consecutive* requests from the same conversation.
- `LlamaCache` — the prefix-keyed multi-state store that would survive
  interleaving — is opt-in via the server's `cache` / `cache_type` /
  `cache_size` settings (`llama_cpp/server/settings.py:143`), and
  `_SERVER_MODEL_KEYS` (`functions/model_pool.py:92`) does not forward them.
  Server defaults apply, so it is off.

**Two consequences, one live today and one incoming.**

*Live:* Silk shares one server across every agent by design
(`functions/model_pool.py`: "a shared client, not a slot"). Two Agent nodes
alternating — or an orchestrator fan-out via `delegate_parallel` — clobber
each other's resident context, so each request re-prefills everything past
the shared system prompt. A, B, A, B reuses almost nothing; A, A, B, B reuses
almost everything. **Parallel delegation is considerably more expensive than
it looks**, and nothing reports this.

*Incoming:* compaction (G14) rewrites the head of the context, collapsing the
common prefix to roughly the system prompt — so the whole surviving context
is re-prefilled, and by construction that context is near the ceiling. Since
spec D25 has the agent's own model produce the summary, the nested
summarization request clobbers `_input_ids` on its way through: **a
compaction costs two full prefills, not one**. On a hosted API that is a
billing line; on a local GPU it is dead wall-clock mid-run.

**Decided:** spec §12 (D41) and invariant I11 — the model-visible prefix
grows only at the tail except at a deliberate compaction. Measurement is
**Phase 1** and nearly free: `verbose` is already forwarded in
`_SERVER_MODEL_KEYS`, and `generate()` prints
`"<n> prefix-match hit, remaining <m> prompt tokens to eval"`. Capture it
across a multi-round run and a fan-out before tuning anything.

**The obvious fix is not free.** Forwarding `cache` / `cache_type` /
`cache_size` is a three-name addition to `_SERVER_MODEL_KEYS`, and
`llama_cpp/server/model.py:334` does the rest. But every completion then ends
with `self.cache[prompt + completion] = self.save_state()`
(`llama.py:1700`), and `save_state` (`:2199`) memcpies the full serialized
context blob plus a copy of the scores array. Against a default `cache_size`
of `2 << 30` (2 GiB) and a large `n_ctx`, the LRU can evict on nearly every
insert — paying the copy and keeping nothing. Enabling it is a measured
trade, not a correction. Decided: spec **D44**.

**The identity needed to fix this already exists.** Each Agent node carries
a persistent `session_id` (`nodes/agent.py:105`), sub-agents get fresh ones
(`subagent.py:177`), and GraphEngine passes it on every request
(`graph_engine.py:260`). `GGUFModelPool.checkout()` increments a counter and
throws it away (`model_pool.py:308`). Three mechanisms hang off that one
seam — affinity (group the queue by session), `LlamaCache` (keep more than
one resident state), multiple backends (one resident context each) — and
they address only the *interleaving* half of the problem; the *rewriting*
half is I11 and the spill hook.

**Decided:** spec **D46** (honour the session id) and **D47**, which sets out
how the three compose and gives a measurement-driven rule for choosing
between them. **"Do nothing" is an explicitly reachable outcome** of that
rule — if prefill turns out to be a small share of request time, none of the
three pays for itself, and the correct response is to stop.

**The measurement is now something a user can run, not only something a
consumer could compute.** The harness landed with Phase 1
(`functions/prefix_stats.py`, `pool.prefix_report()`), but nothing on the
canvas rendered it, so producing the numbers meant reading a dict off a
wire. **2026-09-03:** the Pool Monitor node has a *Prefix reuse* row —
reuse, contention, prefill share, and how many requests were measured —
and it reads "no requests measured yet" until there are some, because 0%
and "nobody looked" lead to opposite decisions. The procedure (which two
runs to capture, and D47's rule applied to what comes back) is in
[docs/prefix_reuse_measurement.md](../prefix_reuse_measurement.md).

**Closed 2026-09-19 — the numbers exist and the rule decided.** Taken
against Silk's own `GGUFModelPool` (gemma-4-E4B Q4_K_M, RTX 3090,
`n_ctx` 16384), two conversations of four rounds each driven from two
threads, at three prompt sizes. Full tables in
[docs/prefix_reuse_measurement.md](../prefix_reuse_measurement.md); the
decision is spec **D91**. At ~1600-token prompts:

| Shape | Reuse | Contention | Prefill | Wall |
|---|---|---|---|---|
| one session | 74.8% | 0% | 33.1% | 1.1 s |
| two at once | **0.4%** | 100% | 74.1% | **4.5 s** |

Which is clause 2 of the rule -- the loss is interleaving -- so
**mechanism A**, built as `functions/session_affinity.py`, on by default,
one checkbox on the GGUF loader and an *Affinity* row on the Pool
Monitor. With it on, two conversations reuse exactly what one does
(74.8%), and the 4250-token case goes from 11.4 s to 3.8 s.

**This gap prediction held exactly** -- "parallel delegation is
considerably more expensive than it looks" was 0.2% reuse and a 2.9x
wall-clock penalty -- but **three things written here were wrong or
missing**, and each was found only by running it:

- **"Prefix reuse is real and automatic" is not universal.** Qwen3.5-4B
  logs `prefix-match found but partial kv removal not supported,
  re-evaluating full prompt`: llama.cpp finds the prefix and re-evaluates
  the whole thing anyway. Reuse is 0% there in *every* shape. That is a
  third failure mode beside contention and prefix instability, it belongs
  to the backend, and the answer is a different model, not a knob.
- **"`verbose` is already forwarded" was true of the pool and false of
  the node.** `nodes/gguf_loader.py` hard-coded `verbose: False`, so the
  server never wrote the lines the meter reads and `prefix_report()`
  returned "nothing measured" on the canvas forever -- while working
  perfectly from a script. *That* is why the numbers waited two weeks for
  someone to produce them, and it is the more useful lesson: a
  measurement that only works off the canvas has not landed.
- **The prefill-share threshold is read off a workload, not off a
  system.** A first capture said 5% -- clause 1, do nothing -- because it
  used 200-token prompts answered in 120 tokens. An agent round is the
  inverse shape. At the sizes Silk actually runs, prefill is 33-80% of
  the request.

**Still open, and only this:** the sub-questions the rule does not
settle for the mechanisms *not* built -- who chooses the backend, and the
down-backend path, if C (D45) is ever built. B's (`LlamaCache` size and
backing, D44) dies with B: A subsumes it.

### G22. A configured hook binding silenced the hook's run-level half — CLOSED 2026-09-19

**Found and closed the same day**, while answering a question about
whether a tool can ship hooks meant only for itself.

`bind_hook_map` (`functions/hook_catalog.py`) applied a configured
binding to *every* event in a hook's map. `usage_meter` spans two kinds:
it counts tool calls on `HOOK_BEFORE_TOOL_EXECUTE` and prints the tally
on `HOOK_AFTER_RUN`. A run carries no tool name, so binding the hook to a
tool bound the reporting half to a name it would never see, and
`HookEntry.applies_to` correctly filtered it out forever.

The symptom, measured on the shipped hook — one run, one `write_file`
call, the only difference being the binding:

| `usage_meter` | log output |
|---|---|
| unbound | `[hook:usage] tools used: write_file×1` |
| bound to `write_file` | *(nothing)* |

Worse than silent: the counting half *was* still bound correctly and
still firing, and `run_started` — which clears the counters — was not, so
the hook accumulated across runs and reported none of it.

This is G3's failure mode arriving through the other door. D15 made a
hook that *looks installed and is not* impossible to build out of a dead
event name; this built one out of a live hook and a legal configuration.
`log_tool_calls` and `timing` were unaffected — their maps are tool
events only — but any future hook with a run-level half inherited the
trap, which is what made it worth a decision rather than a patch.

**Closed by D92.** A binding now applies only to the events that carry a
tool. `bind_hook_map` leaves the rest unbound, and
`HookRegistry.register` refuses a bound registration on a tool-less event
(`UnboundableHookEvent`) instead of accepting one that can never fire.
Bound to `write_file`, `usage_meter` now counts only `write_file` and
still prints its summary.

One test (`test_a_bound_hook_stays_quiet_on_a_tool_less_event`) had
pinned the old behaviour as correct, and was rewritten to assert the
refusal. Worth noting for the next audit: the defect was invisible at
the unit level — the binding was applied exactly as specified and every
entry was well-formed — and only showed up as a log line that never
appeared. The regression test is end-to-end for that reason.

**Residue, not a gap:** a hook still cannot be scoped to a *pack* rather
than a tool, so a pack wanting run-start setup must observe every run.
Nothing needs it today; recorded in D92.

### G21. Write authority over an importable directory is process authority — REPORTED

Every file tool is sandboxed; `import` is not. Module-level code in a file the
agent wrote runs with the **full authority of the Weave process** -- network,
whole filesystem, the user's keys -- however narrow the sandbox was when the
file was written. So a sandbox root that is on the import path is a
*deferred* grant of process authority, redeemable with one `load_suite` call.

Spec **D77** is the mitigation, not a fix: always-approve with a floor no
preset can lower, the diff shown at approval time, and validation moved into
a subprocess *after* approval. Two residues sat under it; both are now
reported rather than silent (`functions/import_reach.py`,
`functions/mcp_reach.py`), and neither is *closed* in the sense of the
authority being narrowed -- Silk cannot narrow either one:

- A user who registers a sandbox root that happens to be importable (inside
  the venv, inside `weave/`, anywhere on `sys.path`) has granted more than the
  file-permissions UI suggests. Cheap check, worth doing: **warn at ToolBox
  evaluation when a writable root is importable** -- the same place a
  whitelisted-but-unregistered node class is reported (D71). D16-D18 (landed
  2026-09-02) makes the *extent* of the grant visible -- `file_permissions`
  is a validated `FileGrants` model on a port that runs ToolSet -> Role ->
  Agent, so what an agent may write is readable off the canvas rather than
  buried in a sandbox handle. It does not close this residue: a narrower
  grant on an importable root is still a deferred grant of process
  authority — but the silence is over. **Built 2026-09-03**
  (`functions/import_reach.py`): the ToolBox node checks its *writable*
  roots at evaluation and says which ones Python will import from, and
  why — inside Weave, inside the environment, or on `sys.path` — in the
  status line beside the root count, and in the log. It reports and never
  refuses: an agent authoring its own plugin (D76) writes into an
  importable tree on purpose, so the defect was the silence, not the
  permissiveness. A relative or blank root is not a finding, because
  resolving one would answer about the process's working directory rather
  than about the root the user chose.
- MCP servers with their own file access (§10) sit outside D77's gate
  entirely: they can write wherever their process can, and Silk neither
  sandboxes nor sees it. Already true today; §19 makes it consequential,
  because now something in the process is willing to import what appears on
  disk. **Built 2026-09-03** (`functions/mcp_reach.py`, D84): when a server
  is mounted, Silk reads the tool list it advertises and names the tools
  that look filesystem-shaped -- writes and reads separately -- in the log
  and in the MCP Server node's status line, with the reason spelt out:
  an MCP server runs in its own process, so Silk's sandbox, grants and
  locks do not apply to it. As with the first residue it reports and never
  refuses, because a filesystem MCP server is a legitimate thing to mount.
  The residue that remains is inherent, not a to-do: the classifier reads
  someone else's names, so a server that hides a write behind `sync_state`
  is not reported, and the notice says "look like" rather than claiming a
  complete list. A verb alone is not a finding either (`create_issue`,
  `delete_row`), because a notice that fires on every tracker server is one
  people learn to ignore.

### G19. Toolchain subprocess writes bypass the file locks across agents — CLOSED

**Closed** by D67 tier 2, in `functions/tools/file_locks.py`: a
writer-preferring readers-writer gate per registered sandbox root, taken
shared by the file tools (which then take their per-path locks) and
exclusive by any `CommandSpec` flagged `writes_files`, for the
subprocess's whole duration. Nested roots are taken together, root gates
before path locks, both in canonical order. The gap statement follows.


The per-path write locks (`functions/tools/file_locks.py`) are process-wide
and deliberately module-global, so every mutating *file tool* is already
serialised across agents -- that part is solved and now spec-level (D67
tier 1). But subprocess tools that rewrite files (`ruff format`,
`cargo fmt`, every `run_*`) never acquire `lock_paths`, and their
`sequential=True` flag only orders execution within one agent's batch
(`functions/tool_box.py:669`). Two agents sharing a tree can interleave a
formatter with an `edit_file` and neither is told. Silent, and concurrent
tool execution across agents is real today (tool batches run on independent
`ThreadedNode` workers even while model calls serialise).

Fix specified at spec **D67 tier 2**: a per-root readers-writer gate, a
`writes_files` flag on `CommandSpec`, root-gates-before-path-locks ordering.
Scope ruling at **D68** (advisory, per-process; long-term ownership via
ledger claims, not locks). Phase 1 item 12.

### G18. `delegate_parallel` is unsound with more than one assignment — CLOSED

**Closed**, all four defects and D54's residue: the fan-out refuses a
duplicate worker with the reason and the fix rather than failing
obscurely (D52.1); depth and chain are restored in a `finally` so a
worker's toolset does not start its next run pre-charged (D52.2); an
over-long assignment list is **refused, never trimmed** — the old slice
reported "8/8 delegations succeeded" for twelve (D52.3); the shared
budget is a `SubBudget` that reserves before it spends and refunds a
parent refusal (D26/T3); and `_run_one` now forwards `on_event` and
`should_stop`, so a fan-out is visible while it runs and can be stopped
between workers (D54). It runs sequentially per D53.

One thing D53 changes but does not settle: with the fan-out sequential, a
worker *could* now take two assignments in turn. It still refuses, because
D53 is explicitly temporary — the fan-out becomes concurrent again once
there is more than one backend to be concurrent across — and a permission
granted now would have to be taken back then. The gap statement follows.


The orchestrator's shape is right — delegation is a normal tool, so it
inherits hooks, role enforcement and `tool_events` for free — but the
fan-out path has four independent defects, and every one of them is silent.
Full treatment in spec §15 (**D52**); in brief:

1. **Same-worker fan-out fails.** `_run_one` writes depth and chain onto
   `spec.toolset` (`functions/orchestrator.py:231-234`), a shared live graph
   object; two assignments naming one worker race, then `RoleBinding.activate`
   refuses the second (`subagent.py:165`). *Run `researcher` on A and on B* is
   a reasonable request that returns `ok=False`.
2. **Depth and chain leak** — set on the child toolset, never cleared, no
   `finally`. Run-scoped state on a graph-scoped object.
3. **The assignment list is truncated silently.**
   `items = [...][:_MAX_PARALLEL]` with `_MAX_PARALLEL = 8`
   (`orchestrator.py:78`, `:356`): twelve assignments become eight and the
   reply says `ok=True`, "8/8 delegations succeeded".
4. **The shared budget races** — see the T3 correction.

And it is the worst case for **G16**: N workers interleaving against one
server that truncates in-flight streams, each with a fresh `session_id`
(`subagent.py:177`) so prefix reuse is zero (**G15**). Spec **D53** rules
that the fan-out runs sequentially until G16 is fixed — which costs nothing,
because `llama_outer_lock` was serializing the requests anyway.

Separately, `_run_one` discards the `on_event` and `should_stop` parameters
`run_subagent` already accepts (`subagent.py:125-126`), so a fan-out is both
invisible while it runs and **uninterruptible** — G8's most severe instance.
Spec **D54**.

### G17. `Clear Context` silently fails to release the pool session — CLOSED

**Closed** by `GGUFModelPool.release_session` and a *set* of bound
session ids: `nodes/agent.py` calls the public method instead of reaching
for `_session_instances`, an attribute of the old multi-`Llama` pool that
this pool never had. Both binding and releasing are idempotent, which is
what stops a per-request `checkout` from counting requests and calling
them conversations. The gap statement follows.


`nodes/agent.py:258` reads `pool._session_instances`, an attribute of the
**old multi-`Llama` pool**; `GGUFModelPool` has no such attribute. The access
is wrapped in `except Exception: log.debug(...)`, so the failure is invisible
and the session is never checked in — `_active_sessions` only ever grows, and
`snapshot()["bound_sessions"]` (the loader's display) drifts upward for the
life of the process.

Low severity on its own — nothing downstream gates on the count today — but
it becomes load-bearing the moment `checkout()` starts using the session id
for affinity or backend routing (**G15**, spec D46/D47), because then a stale
session is a stale route. Fix it with that work.

### G16. The shared server truncates in-flight streams — CLOSED

**Closed** by all three parts of D43, and the record below is what was
wrong. `model_pool.py` forwards `interrupt_requests: false` in the
generated server config; `graph_engine.stream_response` initialises
`finish_reason` to `None` rather than `"stop"` and marks the stats
`truncated`; and `agent_loop` fails the round on a stream that ended
without one, with a message that names the setting — the check stays
whether or not the setting is forwarded, because a remote backend (D45)
can truncate for its own reasons.

Not a performance gap: a correctness one, and it was live.

`llama_cpp/server/app.py` serializes every request through
`llama_outer_lock` / `llama_inner_lock`, so concurrency never reaches the
model — `delegate_parallel` queues. On top of that, the streaming publisher
checks per chunk:

```python
if interrupt_requests and llama_outer_lock.locked():
    await inner_send_chan.send(dict(data="[DONE]"))
    raise anyio.get_cancelled_exc_class()()
```

`ServerSettings.interrupt_requests` **defaults to `True`**
(`llama_cpp/server/settings.py:223`), and Silk's generated config sets only
`host`, `port` and `models` (`model_pool.py:217`) — so the default applies.
**Agent B starting a request truncates agent A's response mid-stream.** A
receives a well-formed `[DONE]`; `OpenAICompatClient.generator()` (`:153`)
breaks on it exactly as it would on a natural stop, so the loop cannot tell
a cut-off turn from a finished one and reasons on against the fragment.

**Decided:** spec **D43** — forward `interrupt_requests: false`, and treat a
stream ending without a terminal `finish_reason` as
`EventError(context="stream_response")`, which is the classification spec D40
already requires. **Phase 1**, ahead of the Phase 2 safety work: until it
lands, no concurrent multi-agent graph is sound.

Note this corrects a prior "non-issue" note carried in T8, which held that
Silk's pool does not depend on cross-request prompt caching. That was
inherited from a hosted-API framing where a cache miss costs money. Locally
it costs latency, and the code shows the dependency is real.

### G20. Silk depends on Weave behaviour that has no version or contract — PARTLY CLOSED

**Half closed (2026-09-03), and the halves are different problems.**

*The contract.* `functions/weave_contract.py` is the declared floor the
entry asked for: every Weave internal Silk reaches into, with the reason
Silk wants it, checked once at plugin import. It does not make any of
them stable -- Silk cannot -- but it turns "a Weave refactor breaks Silk
silently" into a named line in the load log, before anything tries to
use the thing that moved, and into a test that fails in *this* tree the
day one is renamed (`tests/test_silk_weave_contract.py`). A finding
never blocks the load: the nodes that do not touch the missing seam
still work, and a user who can read "Weave moved
`PortRegistry._by_name`" can act on it.

*The node metadata.* Weave's hot-reload work has landed
(`weave/engine/migration.py`, `resolve_node`, `GhostNode`,
`node_state_manifest.json`), so the second half is no longer waiting on
anything: every Silk node that hand-writes its state declares
`node_state_api` **and** now `node_version`, and the migration ladder is
pinned from Silk's side -- an older `node_version` with the same
`state_api` restores clean, and an unknown Silk class resolves MISSING
carrying the suite that would supply it.

**Still open:** Weave's own internals remain unversioned, so the floor
is a list Silk maintains rather than a promise Weave makes. Closing that
is a Weave decision, not a Silk one. The entry stays for it.

*Original text follows for the record.*

#### G20, as first written

Silk reaches into Weave internals that are stable by convention rather than
by declaration: `PortRegistry._by_name` / `_cast_registry` for port
registration (ARCHITECTURE_REVIEW R9), `NODE_REGISTRY` metadata and the undo
command tuple shapes for graph authoring (spec §18), the NodePanel mirror
system for the Decision Inbox (D59), and `emit_stream` / `pulse` semantics
throughout. None of this is versioned, and Weave's own graph files carry a
*format* version that the deserialiser explicitly does not gate on
(`canvas/serializer.py`).

Two consequences. A Weave refactor can break Silk silently at import time,
and there is no declared floor to test against — the same shape as G5 for
Python dependencies, one layer up. And Silk's own nodes carry no version, so
a Silk graph saved today has no defined behaviour when a node's ports change
(a real prospect: D55 makes delegation depth a port, D16 makes file access a
port, §18 adds a whitelist to the ToolBox node).

That plan has since grown the two pieces §19 depends on: a **programmatic**
load API returning a report rather than writing a log line (§3.10), and
**relaunch** -- Weave restarting itself with the session preserved (§3.11),
which is the only correct answer to a core or port-type change and therefore
the escape hatch that makes reload's permanent limits acceptable.

`docs/HOT_RELOAD_PLAN.md` (Weave) specifies the mechanism that closes the
second half — `node_version` / `node_state_api` / `migrate_state`, and a
`GhostNode` so an unknown class never silently drops the node *and its
connections*. Silk should adopt the metadata as soon as it lands, starting
with the nodes whose ports the spec is already changing.

## Open topics

### T1. Design of the approval gate (closes G1)

**Resolved** by spec §7, D30–D35: one inline blocking gate hook, no
approval-state store, durable grants only. Stub kept for inbound links; the
implementation gap is **G1**.

### T2. Hook vocabulary: wire it up or prune it (closes G3)

**Resolved** by D15 and spec §22 q2: the six event-family members were
wired, `HOOK_WRAP_TOOL_VALIDATE` was wired, and the other four `WRAP_*`
names were deleted. `UNWIRED_EVENTS` is empty, so G3 is closed. The
disposition of each event is recorded in the review table in spec §8, and
the reasoning is in [the tool system section](architecture/08-tool-system.md#hooks-and-middleware).
`HOOK_WRAP_TOOL_EXECUTE` remains what the sign-off and approval gates hang
off; `HOOK_WRAP_TOOL_VALIDATE` joins it as the other middleware seam that
can refuse a call before it happens.

### T3. Multi-agent budgeting — *closed*

A fan-out can share one `UsageLimits`, but there is no per-worker
sub-budget: one greedy worker can exhaust the shared budget and every
other worker in the fan-out starts getting `USAGE_LIMIT` events.

**Decided (semantics only):** spec §13 (D26) — a global cap plus optional
per-worker sub-budgets, stated now so the compaction and approval work do
not have to guess, implemented after the core surface.

**Closed (2026-09-02) by building it.** `SubBudget` is a `UsageLimits`
with a parent; `nest(shared, own)` combines them and `run_subagent` calls
it instead of choosing between them. A worker claims from its own budget
first and then the shared one, refunding itself if the parent refuses, so
it is never billed for what it did not get and cannot raise the global
ceiling. The greedy worker now exhausts its own share and the others keep
theirs. The surface followed the same day, because a mechanism nothing
constructs is a mechanism nobody has: the Agent/Orchestrator node carries a
**Budget** field for the shared cap and the Worker node one for a
worker's share (`requests=20, tool_calls=50, output=8k`, empty for no cap).
An unreadable field refuses the run rather than running uncapped.

**Correction (2026-08-30):** this entry assumed the *shared* half already
worked. It does not. `UsageLimits` (`functions/usage_limits.py`) is a plain
dataclass with `+=` counters and separate `check_*` / `record_*` calls, and
imports no lock; `delegate_parallel` threads one instance into N concurrent
workers. Check-then-record is a TOCTOU race, so several workers pass the same
check and collectively overrun the cap — the one global cap fails in exactly
the case it exists for. A correctness bug, not an ergonomics gap. See
**G18** and spec **D52(4)**.

### T4. Plan discovery policy (task store)

**Note (2026-08-31):** spec §16 (D58/D60) now depends on this store: the
Task Hub scans **all** `plan-*.db` under the graph's sandbox roots
(`scan_all`, additive) while agents keep the newest-only discovery. Whatever
policy T4 settles on must keep both readers coherent.

**Second note (2026-08-31):** spec §17 puts a `MacrameTaskStore`
(`TaskLedger`) behind the same protocol. Under that backend, discovery
*finds files* but reading goes through the process-local `LedgerRegistry`
(D62) — never a second open of a live ledger (sole Write Actor per
process). `scan_all` stays as specified for the SQLite fallback.


**CLOSED (2026-09-02)** — spec §11, D23, implemented. A `PlanRef` (root,
db file, plan id, label) is the plan's identity; `SqliteTaskStore` takes an
explicit `db_path` and, given one, opens that file and no other. The new
`Silk Task` node (`nodes/task.py`) emits the reference, the ToolBox node
passes it to `attach_task_tools(plan=...)` through its build recipe (so
derived ToolSets keep the same plan), and the Plan Viewer's `plan_ref`
input outranks a bare `root`.

Newest-by-mtime discovery is *kept* as the unnamed case, deliberately: it
is also the mechanism by which several agents in one root share one plan,
and an agent with no Task node must still be able to plan. What changed is
that it is no longer the only answer, so two unrelated plans in one root
stop cross-discovering. `SqliteTaskStore.scan_all()` (additive, read-only)
lists every plan under a root with its goal and open-task count — the Task
node's dropdown today, the Task Hub's scan under D58/D60 next.

**Second closure (2026-09-03): discovery is backend-blind.** The note
above required whatever policy T4 settled on to keep both readers
coherent; §17 then added a second *backend* under the same protocol, and
discovery was the one layer still built out of `plan-*.db`.
`functions/plan_discovery.py` scans both kinds into one newest-first list
with a `backend` field, and the file extension is what says which store
opens a row -- so the Task node's dropdown, the D58 hub's lanes and
`PlanRef` all work on a ledger plan without any of them learning what a
ledger is. `history.macrame` is excluded by name: it is the root's
memory, not one of its plans.

Tests: `tests/test_silk_plan_identity.py`, `tests/test_silk_task_node.py`,
`tests/test_silk_plan_discovery.py`.
(The `Sign-Off` node named in the original entry is deleted by D32; the Plan
Viewer is the only remaining plan consumer.)

### T5. Default delegation depth

**Resolved** by spec §15, D55, and **implemented** (Phase 3 item 0): one
`DEFAULT_MAX_DEPTH = 2` in `functions/orchestrator.py` for runtime and node
alike, exposed as the `Silk Orchestrator` node's editable `max_depth` port.
Recorded chiefly so the divergence stops being re-discovered. Stub kept for
inbound links.

### T6. HTML rendering floor — CLOSED

`plan_render` degrades to `None` (→ plain text in the Plan Viewer) when
`mordant` is missing. The question was the minimum rendering guarantee:
plain text always, or `mordant` as a soft requirement with a visible
notice when the styled path is unavailable.

**Decided and built 2026-09-03: plain markdown is the floor, and the
degradation is a log line — not a widget.** Every plan stays legible with
nothing installed; `mordant` is an upgrade (task-list checkboxes, emoji
shortcodes, mermaid, highlighting), never a requirement.

The second half is the part worth keeping: a missing optional dependency
is an *install* fact, not a property of the user's graph. A permanent
notice on the node would put it in front of someone who may not be able
to act on it, every time they open the canvas — so `renderer_notice()`
goes to the log, once per process, and the viewer shows only the plan.
Now a general rule in
[18 — Design rules](architecture/18-design-rules.md#design-rules).

The level says how bad it is, and that generalised past this case: a
missing dependency **with** a fallback is a `warning` — nothing is
broken, but the surface is quietly worse than it should be — and one
**without** a fallback is an `error`, because the capability is simply
gone. `mordant`, the `gguf` header package and the SQLite task store are
the first kind; the history ledger is the second, since no ledger means
no `recall` at all and an empty search must not read as "nothing
happened".

An *installed* renderer that raises is a third case and stays a warning:
the fallback is the same, but that silence was not earned — it is a bug
somewhere, not a choice someone made at install time.

### T7. Durable event sink (JSONL per run) — CLOSED

The event dicts already carry `event` / `ts` / `run_id` / `seq`
([Event streams](architecture/15-event-streams.md#event-streams)).
Writing them as JSONL per run gives debug replay at a small fraction of a
session-substrate cost; the dsh and pi reviews each recommend it
independently. Decision on record: build only when a real debugging need
appears, not speculatively — retrofitting persistence *shapes* into a
running system is the expensive direction. If it lands, it must honour the
content-free observability rule
([18 — Design rules](architecture/18-design-rules.md#design-rules)):
metadata only, never prompts / completions / tool payloads.

**Still open, and now load-bearing.** The spec schedules compaction in full
(§12) and lists T7 under G14(e) as a recommended precondition, because
compaction is a lossy projection of the run and the dropped range is
otherwise unrecoverable. The call — in or out of the spec's Phase 2 — has
not been made. Two arguments that did not exist when this entry was written:
the unified event vocabulary (D2) means a sink writes one typed stream
rather than three ad-hoc ones, which is the cheap moment to add it; and D30
puts a human decision inside the run, which is exactly the kind of thing an
audit trail should retain.

**Boundary set by spec §17 (2026-08-31):** the Macrame ledger takes the
*distilled* layer (turns, runs, task transitions, sign-offs, compaction
events); the raw `tool_events` firehose stays JSONL — events are a log,
not belief. T7's open call (build it, and when) is unchanged, but its role
is now defined rather than speculative, and D65 keeps the firehose out of
the ledger by construction.

**Built 2026-09-03** (`functions/event_sink.py`, spec D85). Compaction is
what made the call: it drops turns permanently, so after a long run the
events are the only account of its middle. One JSONL file per run under
`~/.weave/silk/runs/`, in the wire vocabulary the `events` port already
carries -- a second consumer of one stream, not a second stream.

The content-free rule is applied *more* strictly than on the wire, which
is the part worth remembering: `to_wire` drops the biggest content fields
but a delta still carries its text and a tool call its arguments, and
what is acceptable for a widget showing the run it belongs to is not
acceptable for a file that outlives it. Every free-text field becomes a
length (`delta` → `delta_chars`), a call's arguments become their key
names and total size. Off by default (a checkbox on the Agent node),
capped per run, pruned to the newest 50, and disabled-with-one-log-line
on any `OSError`: a log that damages the run it records is worse than no
log.

### T9. Graph authoring: how far does an agent's build authority go?

Spec §18 (D69–D74) settles v1: six tools, a default-deny whitelist on the
ToolBox node, every mutation an undoable command, destructive calls scoped to
what the run created, and a refusal to touch the agent's own execution path.
What is deliberately unsettled:

- **Widget configuration** (§22 q9) — without it the agent builds skeletons.
- **Whether an agent may edit the user's pre-existing graph** rather than only
  its own additions. v1 says no. The approval story for "yes" is much
  larger than one gate: the human would need to see a *diff* of the proposed
  change, which is a different UI from the per-call approval of D48.
- **Whether a built graph should be reviewable before it is applied** — an
  agent proposing a subgraph as a *plan* (a value on a port, or a ledger
  assertion) that a human applies with one gesture, rather than mutating the
  canvas call by call. This is the strictly safer design and it inverts D70:
  no main-thread seam is needed at all, because nothing is applied from a
  worker thread. It is not chosen for v1 because incremental placement is
  what makes the tool usable interactively — but if D73's guard rails start
  accumulating exceptions, that is the signal to switch.

### T10. Self-modification: how far does the agent's build authority go?

Distinct from **T9**, which is about the *graph*; this is about *code*. Spec
§19 settles v1: the agent writes plugins into its own root (D76), loading is
always human-approved with the diff in view (D77), the linter gates version
discipline (D78), and a restart is a queued request at a turn boundary (D79).
What is deliberately unsettled:

- **Editing Silk itself**, or Weave core. Currently refused by D76 for the
  same reason D73 refuses graph edits to the agent's own execution path -- and
  with an extra problem the graph case does not have: the code that would
  review the change is the code being changed. If it is ever allowed, the
  shape is almost certainly *propose a patch, relaunch to apply*, never
  in-session reload.
- **Auto-load and auto-retry** (§22 q10, q11). These two together are what
  turn a supervised loop into an unattended one; they should be decided
  together, not separately, and probably not affirmatively.
- **Whether an agent may approve another agent's load.** No, under D77 --
  approval is a human act. Worth recording because an orchestrator with a
  reviewer sub-agent makes the question look reasonable, and it is not: the
  reviewer is the same class of thing as the author, running with the same
  authority the load is about to grant.

### T8. Context budget under raised autonomy (compaction — G14)

**Resolved** by spec §12: option C (loop-policy auto-compaction) in full,
with option A (the spill hook) alongside — and per **G15** / spec D41, A
carries the load first because it is prefix-preserving. **Option B built
2026-11-02** as the `compact_context` tool (tool group `context`). Option B (an agent-invoked
`compact_context` tool) stays deferred as an escape hatch, only if the model
itself needs to ask for a reset. Stub kept for inbound links; the
implementation checklist and the interim `UsageLimits.input_tokens`
invariant live in **G14**.

### T11. A verbatim transcript: rewind, fork and resume from the record

**Design written 2026-11-17, not built**:
[TRANSCRIPT_LEDGER_PLAN.md](../TRANSCRIPT_LEDGER_PLAN.md). No durable,
complete record of the context exists: the Agent node's history loses its
head on compaction (`GraphEngine.replace_history_prefix`), the event sink
is metadata only (T7), and `history.macrame` keeps filtered turn text
without tool arguments or results (`functions/remember.py`). The plan
records the engine's three history mutations verbatim as a tree in
`<root>/transcript.macrame` (messages with `PARENT` edges, a superseded
head pointer, compaction and branch-summary entries, large content as
hashed blobs), and rebuilds the Agent node's history from it for resume,
rewind and fork. Opt-in per node, under the sandbox root. Open: the
ledger thread hang (`test_only_one_agent_wins_a_contested_claim`) must be
understood before a per-message writer runs on worker threads; small
inline secrets cannot be removed from a ledger file.

## Deliberately not planned

Machinery a much larger harness (pi — ~149k lines of TypeScript) needs but
Silk (~11k lines of Python, atomic runs over a graph) declines, with the
reason on record (pi-harness review, D.6). Revisit only if the stated
trigger changes; the list exists so the question isn't re-derived from
scratch.

| Machinery | Why not |
|---|---|
| Durable session runtime (write-once entry tree, mutable registers, usage ledger, crash-position recovery) | Silk runs are atomic and graph-pulsed; a dead run is re-pulsed. The product shape excludes the problem. D30 makes a run *block* on a human without making it resumable: a run that dies while waiting loses the prompt and is re-pulsed like any other. |
| Mid-run steering / follow-up queues | Runs stay atomic. D30 does put a human decision inside a run, but an approval gate is not a steering channel: it answers one yes/no about one specific call and accepts no new instructions. Revisit only if users need to redirect a run in flight. |
| Multiple interception generations (callbacks → events → durable hooks) | One audience (graph authors), one surface. Revisit only if third-party Python extension packs become a real demand. |
| Lanes / continuable subagents | Need a session substrate; one-shot delegation with depth/cycle guards and a shared budget covers the current fan-out (T3 aside). The subagent question this row used to leave open — who answers an approval prompt raised inside a subagent — was closed as "a subagent has no node UI of its own (spec D48), so under D36 it denies". **Revised 2026-11-02:** a delegated worker now asks the human its parent run asks, through `RelaySeam` (`functions/decision_seam.py`), labelled with the delegation chain; the parent seam's timeout, Stop and failure paths decide, so D36 holds. With no parent seam a worker still denies, and a durable grant is still the headless route. |
| Token metering (per-session replay folds, revisioned measurements) | Unnecessary at stock bounds. (Compaction was on this list until 2026-07-25; it is now a required mechanism, specified in spec §12 and tracked as [G14](#g14-compaction-is-not-implemented-required-mechanism).) |
| ~~KV-cache management~~ | **Removed 2026-08-30.** Held to be unnecessary because Silk was thought not to depend on cross-request prompt caching. It does — locally the dependency is paid in latency rather than money. Now [G15](#g15-prompt-prefix-reuse-is-unconfigured-and-unmeasured) / spec D41, D44, I11. |
| ~~Single model backend~~ | **Removed 2026-08-30.** `GGUFModelPool` assumes one spawned local server; the pool is to hold N named backends, local or remote (litellm and similar). Now [G11](#g11-openaiclientmock-is-the-production-client) / spec D45. |
| Approval / acknowledgement node | The answerer is the Agent node's own stream output UI (spec **D48**). A node form is impossible without an inbound mid-compute channel Weave does not have — inputs are gathered once, before `compute()`, and the Agent blocks *inside* it. Worked through and rejected in full at spec **D51**, including what the node form would have bought. Re-derived three times now (D12, D32, D51); the idea may return as a *configuration* surface — an Approval **Policy** node feeding the run-start policy snapshot (D38) — never as a runtime backchannel. *Centralizing* the N-agent case is solved without a node: a Decision Inbox **dock** built on Weave's NodePanel mirror system, spec **D59** — and the rule that makes all of this stop recurring is now invariant **I12** (node iff turn boundary). |
| Multi-package workspace machinery (sub-path exports, lockstep versions) | Organizational overhead for a monorepo Silk is not; the two-layer import rule is the same invariant at the right scale. |
