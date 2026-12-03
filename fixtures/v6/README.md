# V6 `.weave` migration fixtures

The first two migration fixtures for `silk-nodes` (plan §18). They are real V6
`.weave` documents saved by Python Silk, copied here from the Weave checkout root
(`silk_test_v01.json`, `silk_test_v02.json`, never committed there) after a scan for
secrets and machine-specific paths.

| file | bytes | sha256 |
| --- | --- | --- |
| `silk_test_v01.json` | 245288 | `aa88f5e47cddd75f49c636e26c98d00e8e026ab3b19cd1a3ebcafe214b451ee4` |
| `silk_test_v02.json` | 503227 | `1c1dbb2679f0c2e303976fb02a85fdbab32d43fa002175c7cf0f18d20a1e74fa` |

Byte-exact: 2-space indent, CRLF line endings, no trailing-space or key-order changes.
`v01` is byte-identical to its source (nothing to scrub); `v02` differs from its source
only in the four `silk_agent.history` leaves listed under "What was scrubbed".

## Document shape

`{"format": "weave-document-1", "meta": {"version": "4.3"}, "canvas": {}, "view": ...,
"panels": ..., "groups": [], "nodes": [...], "connections": [...]}` — the same eight
top-level keys in both files, in the same order. `panels.layout` is a
`LaceDockingSystem` schema 1 with a single `main` container; `panels.static` names the
pinned panels (`Task Hub` in `v01`; `Task Hub` + `Plan Viewer` in `v02`).

Each node carries `id`, `class`, `suite`, `version`, `state_api`, a `state` block
(ports, geometry, `widget_data`, kind-specific blobs) and a `document` block (the same
node in the recorded `.weave` form: `uid`, `class`, `title`, `state`, `recorded`,
`meta`, `inputs`/`outputs` as `[name, type]` pairs, `params`).

| | `silk_test_v01.json` | `silk_test_v02.json` |
| --- | --- | --- |
| nodes | 60 | 14 |
| connections | 12 | 14 |
| groups | 0 | 0 |
| distinct node classes | 10 | 13 |

## Node classes (13 across both)

Version and `state_api` are per class; both files agree.

| class | suite | ver | api | v01 | v02 |
| --- | --- | --- | --- | --- | --- |
| `SilkOpenCodeGoNode` | `weave.plugins.silk.nodes.opencode_endpoint` | 2 | 2 | 6 | 1 |
| `SilkToolBoxNode` | `weave.plugins.silk.nodes.toolbox` | 4 | 4 | 6 | 1 |
| `SilkToolSetNode` | `weave.plugins.silk.nodes.toolset` | 1 | 1 | 6 | 1 |
| `SilkAgentNode` | `weave.plugins.silk.nodes.agent` | 3 | 1 | 5 | 1 |
| `SilkTaskHubNode` | `weave.plugins.silk.nodes.task_hub` | 1 | 1 | 4 | 1 |
| `SilkTaskNode` | `weave.plugins.silk.nodes.task` | 1 | 1 | 4 | 1 |
| `SilkHookMonitorNode` | `weave.plugins.silk.nodes.hook_monitor` | 1 | 1 | 5 | 1 |
| `ChatDisplayNode` | `weave.plugins.silk.nodes.chat_display` | 1 | 1 | 5 | 1 |
| `FolderPathInputNode` | `weave.library.paths` | 1 | 1 | 5 | 1 |
| `GenericDisplayNode` | `weave.library.generic_display` | 1 | 1 | 14 | 2 |
| `SilkPlanViewerNode` | `weave.plugins.silk.nodes.plan_viewer` | 1 | 1 | – | 1 |
| `PoolMonitorNode` | `weave.plugins.silk.nodes.pool_monitor` | 1 | 1 | – | 1 |
| `StringInputNode` | `weave.library.basic` | 1 | 1 | – | 1 |

`FolderPathInputNode`, `GenericDisplayNode` and `StringInputNode` are Weave library
classes, not Silk ones; `ChatDisplayNode` is Silk's (§15.1 row 5), and
`tests/v6_fixtures.rs` checks it with the rest of Silk's. The two deprecated ONNX loader classes are absent,
so the `supersedes` → `silk.onnx_loader` path in §18 is not exercised by these fixtures.

## Port types

No connection in either file is a typed data wire: every edge is
`"type": "NodeTrace"` (12 in `v01`, 14 in `v02`). Wire descriptors therefore appear only
as port datatypes, not as edge types.

`state.inputs[].datatype` / `state.outputs[].datatype` vocabulary across both files (17):

`any`, `bool`, `dict`, `dirpath`, `dirpath_list`, `exec`, `file_permissions`, `int`,
`mcp_servers`, `model_handle`, `silk_classifier`, `silk_plan`, `silk_role`,
`silk_toolbox`, `silk_toolset`, `string`, `toolchains`

`document.inputs` / `document.outputs` carry the V6 recorded type names, which are the
same names in the older capitalisation: `Bool`, `Dict`, `DirPath`, `Exec`, `Generic`,
`Int`, `String`, plus the already-lowercase wire names above. Expect both spellings from
the same repository (see "Gotchas").

`gguf_model` does not appear anywhere: the fixtures are all post-rename and already use
`model_handle`.

Per class (inputs → outputs):

- `SilkOpenCodeGoNode`: `model: string`, `context_length: int`, `credential: string`,
  `supports_tools: bool` → `model_obj: model_handle`
- `SilkToolBoxNode`: `sandbox_roots: dirpath_list`, `toolchains: toolchains`,
  `mcp: mcp_servers`, `plan: silk_plan`, `embedding_model: model_handle` →
  `toolbox: silk_toolbox`, `root_paths: dirpath_list`
- `SilkToolSetNode`: `toolbox: silk_toolbox`, `permissions: file_permissions` →
  `toolset: silk_toolset`, `permissions: file_permissions`
- `SilkAgentNode`: `model_obj: model_handle`, `toolset: silk_toolset`,
  `role: silk_role`, `system_prompt`, `user_prompt`, `inbox: agent_message`,
  `run: exec`, `inference_settings: dict`, `permissions: file_permissions`,
  `budget`, `classifier: silk_classifier` → `response`, `outbox: agent_message`,
  `events: dict`, `done: exec`
- `SilkTaskHubNode`: `roots: dirpath_list`, `event: dict`, `refresh: exec` →
  `plans_json: dict`, `pending: int`
- `SilkTaskNode`: `root`, `root_paths: dirpath_list`, `plan_choice`, `plan_name` →
  `plan: silk_plan`
- `SilkPlanViewerNode`: `root`, `plan_ref: silk_plan`, `plan: dict`, `event: dict` →
  `plan_json: dict`, `plan_text`, `plan_html`
- `SilkHookMonitorNode`: `event: dict` → `counts: dict`
- `PoolMonitorNode`: `model_obj: model_handle`, `refresh: exec` → `pool_status: dict`
- `FolderPathInputNode`: → `path: dirpath`
- `StringInputNode`: → `text: string`
- `ChatDisplayNode`: `event: dict` →
- `GenericDisplayNode`: `data: any` →

## Connections (port pairs seen)

`v01`: `toolbox→toolbox` x2, `events→event` x3, `done→refresh`, `model_obj→model_obj`,
`outbox→data`, `path→root_paths`, `path→roots`, `path→sandbox_roots`, `response→data`.

`v02`: `events→event` x2, `path→root` x2, `done→refresh`, `model_obj→model_obj`,
`path→roots`, `path→sandbox_roots`, `pending→data`, `plan→plan`, `plan→plan_ref`,
`plans_json→data`, `toolbox→toolbox`, `toolset→toolset`.

## Saved state to migrate

`state.widget_data` per class:

| class | `widget_data` keys |
| --- | --- |
| `SilkOpenCodeGoNode` | `model`, `context_length`, `credential`, `supports_tools` |
| `SilkToolBoxNode` | `max_read_kib`, `placeable_nodes`, `hooks_config`, `category_filter`, `enabled_tools` |
| `SilkToolSetNode` | `checked_tools` (`list[str]`, 38 in `v01`, 37 in `v02`; one empty list in `v01`) |
| `SilkAgentNode` | `user_prompt`, `btn_clear`, `decision`, `budget`, `btn_run` |
| `SilkTaskHubNode` | `btn_rescan` |
| `SilkTaskNode` | `plan_choice`, `plan_name` |
| `SilkPlanViewerNode` | `btn_refresh` |
| `PoolMonitorNode` | `btn_refresh` |
| `SilkHookMonitorNode` | `btn_clear` |
| `FolderPathInputNode` | `internal_path` (also mirrored in `state.path_content`) |
| `StringInputNode` | `internal_text` |
| `ChatDisplayNode`, `GenericDisplayNode` | none |

Kind-specific blobs outside `widget_data`:

- `SilkToolBoxNode.seen_tools`: `list[str]`, 52 tool names (identical in every ToolBox
  node of both files).
- `SilkAgentNode.silk_agent`: `{"history": [...]}`. Empty in all five `v01` agents;
  `v02`'s agent has 245 entries with three entry shapes — `{role, content}` (15, user),
  `{role, content, stats, tool_calls}` (109, assistant), and
  `{role, name, tool_call_id, content}` (109, tool) — plus `{role, content, stats}` (12).
  109 `tool_calls` in total. This is the §18 "agent history" import path.
- `SilkToolBoxNode.widget_data.hooks_config`: `{"names": [...], "configs": {...}}`;
  `placeable_nodes`: 95 names in `v01`, 102 in `v02`; `enabled_tools`: 48 / 51.

## What was scrubbed

Scanned both files for credentials, tokens (`sk-`, `hf_`, `AIza`, `gh*`, `AKIA`, `ya29`,
`xox*`, `xai-`, JWTs, bearer headers, private keys), URLs, e-mail addresses, and local
paths (drive letters, UNC, `/home`, `/Users`, `.okfgraph`, `.weave`, sandbox/temp
folders).

Found: **no secret values, no URLs, no credentials of any kind**. The only
credential-shaped fields hold credential *names* (`"OPENAI_API_KEY"`-style,
`"OPENCODE_API_KEY"` here), which §18 keeps in graphs by design.

Ten machine-specific path substrings in `v02` (in `silk_agent.history[8, 41, 60, 70]`,
some inside JSON-in-a-string tool payloads) were rewritten; `v01` needed nothing:

| original shape | replacement |
| --- | --- |
| `<home>\Python\Weave\weave\plugins\numpy` | `/fixtures/project/weave/plugins/numpy` |
| `<home>\Python\Weave\weave\plugins\polars` | `/fixtures/project/weave/plugins/polars` |
| `<home>\Python\Weave\weave\plugins\silk` | `/fixtures/project/weave/plugins/silk` |
| `<home>\.weave\plugins` | `/fixtures/home/.weave/plugins` |

No node `class`, `id`, `uid`, port name/type, connection, `widget_data` key,
`node_state`, or version was touched: 4 string leaves changed, everything else in both
files is byte-identical to the source.

## Gotchas for the loader

- `v01` node 35 (`SilkOpenCodeGoNode`, same uid as node 0) has **no `state` block** and
  `document.recorded: false` — a node that was never recorded. Parsing must tolerate a
  node with only `id`, `class` and `document`.
- `SilkAgentNode` writes `String` / `Exec` / `Dict` datatypes in `v01` but `string` /
  `exec` / `dict` in `v02`; other classes are lowercase in both. Port-type resolution
  has to be case-insensitive, at least for these three.
- `FolderPathInputNode` stores `..\toolbox_tests` in `internal_path` (relative to the
  sandbox root, no drive). It is portable as-is and was left alone.
- Both files are CRLF. `contracts/**` is `-text` in `.gitattributes`; JSON here is not
  pinned, so a byte-exactness test should hash the bytes as checked in, or normalise
  line endings before comparing.

## One fixture per kind (`kinds/`)

`kinds/<Class>.json` is plan §18's "one fixture per kind, generated from Python
Silk by a one-off script": a V6 node document of a freshly created instance with
its default state, in the same shape as the nodes above (`id`, `class`, `suite`,
`version`, `state_api`, `state`, `document`). All 40 classes of Appendix B have
one. They are written by `crates/silk-nodes/export_v6.py` (run from the Weave
checkout root with `.venv-dev`), committed, and regenerated deliberately — see
that script's docstring and `crates/silk-nodes/README.md`.

Differences from the two hand-copied sessions, all expected:

- a fresh instance's `uid` is `uuid5` of the class name, so a regeneration is a
  diff only where something changed, and its geometry is what a new node has;
- `state.widget_data` is the *default* value of every widget, not what a user had
  typed (V6 saved `"Cancel Run"` mid-run; a fresh agent says `"Start"`);
- `document.params` is every persisted control's default, with an `action`
  control's text as its value (a button's saved value is its label);
- the files are LF, one node each, not a session.

They are scrubbed like the sessions above: the Weave checkout became
`/fixtures/project` and the home directory `/fixtures/home`. No secret values
were found — the only credential-shaped values are credential *names*
(`HF_TOKEN`, `OPENCODE_API_KEY`), which stay by design.
