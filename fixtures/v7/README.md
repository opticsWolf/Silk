# Silk's v7 fixtures

Four `weave-document-1` session files, written by hand against the declarations in
`crates/silk-nodes/declarations/` and held to them by
`crates/silk-nodes/tests/v7_fixtures.rs`. Nothing here is a V6 file: a v6 graph's
class names are refused by `silk_nodes::LEGACY_V6_CLASSES`, and the value of these
fixtures is that every class, port, datatype and saved control in them is one v7
actually has.

## The format

As Weave's `document::persist` writes it (`to_text`: two-space indent, a final
newline):

```json
{"format": "weave-document-1",
 "nodes": [{"id": "<uid>", "class": "silk.endpoint",
            "document": {"uid": "<uid>", "class": "silk.endpoint", "title": "Endpoint",
                         "state": "NORMAL", "recorded": true,
                         "meta": {"pos": [80.0, 120.0], "size": null, "minimized": false, "color": null},
                         "inputs": [["provider", "string"]], "outputs": [["endpoint", "endpoint"]],
                         "params": {"provider": "lmstudio"}}}],
 "connections": [{"source_node_id": "<uid>", "source_port_name": "endpoint",
                  "target_node_id": "<uid>", "target_port_name": "endpoint", "type": "NodeTrace"}],
 "groups": []}
```

* `document.inputs` / `document.outputs` are the kind's declared ports, in
  declaration order — what a save of a built node carries.
* `document.params` holds the controls the node *persists*, and only those: a
  `display` or an `action` control is drawn from the declaration and has nothing to
  restore.
* A wire is a `NodeTrace` between one node's declared output and another's declared
  input.

## The four graphs

| file | what it wires |
|---|---|
| `prompt_agent_chat.weave` | `silk.endpoint` → `silk.model` → `silk.agent`; `silk.prompt`'s `chat` (exec) → the agent's `run`; the agent's `events` → `silk.chat_display` and `silk.hook_monitor` |
| `toolbox_role_agent.weave` | `silk.toolchain` + `silk.mcp_server` → `silk.toolbox` → `silk.toolset` → `silk.role` → `silk.agent`; `silk.task` → `silk.plan_viewer` |
| `orchestrator_workers.weave` | `silk.model_endpoint` + `silk.opencode_zen` → `silk.model_fallback` → `silk.worker` → `silk.worker` → `silk.orchestrator`; `silk.prompt` → the orchestrator; its `events` → `silk.chat_display` and `silk.task_hub` |
| `classifier_pipeline.weave` | `silk.classifier_loader` + `silk.jev_loader` → `silk.ensemble`; the loader → `silk.classifier`; `silk.onnx_loader` (role `embedding`) and `silk.reranker_loader` stand ready for a Brocart graph; `silk.converter_settings` → `silk.document_converter` |

The knowledge-graph node kinds (`silk.knowledge_graph`, `silk.okf_ingest`,
`silk.okf_query`) moved to the `opticswolf/brocart` plugin, so no fixture here
places one; Weave's own fixture uses `brocart.knowledge_graph` instead.

## Two places the declarations, not the sketch, decide

Both are visible in the files, and both are why `tests/v7_fixtures.rs` checks the
*declarations* rather than a drawing:

* **`silk.inference_settings` has no inlet to feed.** Its `gen_params` output is
  real — a `gen_params` wire — but no v7 kind declares a `gen_params` inlet: V6's
  Agent `inference_settings` port was dropped when sampling moved to the model
  node, and `silk.gguf_loader`'s `inference_settings` inlet is a plain `dict`.
  `toolbox_role_agent.weave` therefore carries the Samplers node with no outgoing
  wire instead of inventing a port that no kernel reads.
* **`silk_classifier` is not `classifier_model`.** `silk.ensemble`'s `classifier`
  output and `silk.classifier`'s `classifier` output are `silk_classifier`; the
  only declared inlet of that type is `silk.agent`'s `classifier`. So
  `classifier_pipeline.weave` stops at the chain: both loaders feed the
  ensemble's `classifier_a`/`classifier_b`, the decision loader feeds
  `silk.classifier`'s `classifier_model`, and the `silk_classifier` outputs are
  what an agent consumes in a graph that has one.

## What the suite checks

1. it is a session file (`format`, nodes, wires, `groups: []`, unique uids);
2. every node names a `silk.*` kind `kind()` resolves and `LEGACY_V6_CLASSES` does
   not contain;
3. every saved control is one the kind declares and persists, carrying what that
   control carries (`declaration::control_violations`);
4. every wire joins a declared output to a declared input of the same datatype —
   an exact match, `any`, or one of `silk.model_fallback`'s grown `model_N`
   members;
5. every kind's kernel builds with `(entry.make)()` and round-trips
   `get_state`/`set_state`.

Each node's `inputs` and `outputs` are copied from its declaration, in declaration
order — that is what a save of a built node carries — and every wire and every
saved control is checked against that declaration. A port renamed in a declaration
therefore fails here as a wire to a port no kind has, which is the point: these
files cannot silently be older than the kinds they use.
