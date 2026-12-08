# The Python-era archive

> **Archived.** These documents describe Silk's retired Python implementation; the last commit that carries that code is tag `v0.1-python-archive`.

Python Silk — `functions/`, `nodes/`, `widgets/`, `tests/`, `__init__.py`,
`pyproject.toml`, `weave-plugin.toml` and `.github/workflows/checks.yml` — was
removed once the Rust workspace replaced it. Every file of it is still on tag
`v0.1-python-archive`:

```sh
git show v0.1-python-archive:functions/agent_loop.py
git ls-tree -r --name-only v0.1-python-archive functions/ nodes/ widgets/
```

## What is here

| Path | What it was |
|---|---|
| [`NODES.md`](NODES.md) | every node, its ports, and a worked example graph |
| [`TOOLS.md`](TOOLS.md) | the built-in tools, the sandbox, and how to register your own |
| [`OPEN_TOPICS.md`](OPEN_TOPICS.md) | known gaps and open design questions, each cited to the code that established it |
| [`architecture/`](architecture/README.md) | the two-layer split, model pool, tool system, agent loop, hooks, task/sign-off system |

The three documents carry the archive banner under their title. The numbered
files in `architecture/` do not: they are the byte-exact split of the old
single-file `ARCHITECTURE.md`, and [its README](architecture/RECONSTRUCT.md)
merges them back, so a banner in any of them would break that reconstruction.
The folder's own `README.md` carries the banner instead.

## Why keep them

They are the only description of the behaviour the Rust crates were ported
from, and the Rust code cites them by name — a doc comment that says "Python's
`text_input` (`functions/port_text.py`), kept" is readable only with the Python
tree in reach. Read them for provenance and for the reasoning behind a rule;
never as a description of the current workspace. The current design is Weave's
`docs/SILK_RUST_PLAN.md`, and the node contract is
[`crates/silk-nodes/README.md`](../../crates/silk-nodes/README.md).
