# -*- coding: utf-8 -*-
"""Record Python Silk's event streams for the parity scenarios.

Copyright (c) 2026 opticsWolf

SPDX-License-Identifier: AGPL-3.0-only

Runs every scenario in ``scenarios.json`` through Python Silk's
``AgentLoop`` with a scripted engine and toolbox, and writes the raw event
streams to ``recorded.json``. ``tests/parity.rs`` replays the same spec on
the Rust loop and compares the two after normalising ids and timings
(SILK_RUST_PLAN 19.3). Re-run it whenever Python's loop or a scenario
changes:

    python crates/silk-core/tests/parity/record.py

The engine is Python's test ``FakeEngine`` plus what a real engine does
with the budget (``graph_engine``): one request reserved per attempt, one
output token per delta, and the prompt recorded once the request has
succeeded, which Python's engines do not yet do (the Rust loop does; the
input cap is a whole-run cap by its own docstring).
"""

from __future__ import annotations

import dataclasses
import json
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[4]), str(HERE.parents[6])]

from silk.functions import agent_loop as agent_loop_mod  # noqa: E402
from silk.functions.agent_loop import AgentLoop  # noqa: E402
from silk.functions.compaction import Compactor  # noqa: E402
from silk.functions.reflection import ReflectionConfig  # noqa: E402
from silk.functions.run_control import RunControl  # noqa: E402
from silk.functions.stream_events import event_type  # noqa: E402
from silk.functions.usage_limits import UsageLimits  # noqa: E402

# The backoff is real time in Python; the scenarios only need the order.
agent_loop_mod.RETRY_BACKOFF_BASE_S = 0.001

CAPS = {
    "requests": "request_limit",
    "tool_calls": "tool_calls_limit",
    "input_tokens": "input_tokens_limit",
    "output_tokens": "output_tokens_limit",
    "cost": "cost_limit",
}


def fence(name: str, args: dict) -> str:
    """The Rust ``calling::fence`` byte for byte (serde_json, insertion order)."""
    body = json.dumps({"name": name, "arguments": args}, separators=(",", ":"),
                      ensure_ascii=False)
    return f"```tool_call\n{body}\n```"


def render(reply: dict) -> dict:
    if "fail" in reply:
        return reply
    parts = [reply["text"]] if reply.get("text") else []
    parts += [fence(n, a) for n, a in reply.get("calls", [])]
    out = {"text": "\n".join(parts)}
    for key in ("fail_after", "stats"):
        if key in reply:
            out[key] = reply[key]
    return out


class Engine:
    def __init__(self, spec: dict):
        self._replies = [render(r) for r in spec["replies"]]
        caps = {CAPS[k]: v for k, v in spec.get("caps", {}).items()}
        self.usage_limits = UsageLimits(**caps)
        self.reflection_config = ReflectionConfig(
            max_retries=spec.get("max_retries", 2))
        self.history: list[dict] = []
        self.last_stats: dict = {}
        self._stopped = False
        self._prompt = spec.get("prompt_tokens", 1)
        if spec.get("system_prompt") is not None:
            self.system_prompt = spec["system_prompt"]
        # The fallback chain after the first model (D89), as FakeEngine.chain.
        self._chain = list(spec.get("chain", []))
        self._position = 0
        self._window = spec.get("window")

    def stream_response(self, gen_params):
        self.usage_limits.reserve_request()
        reply = self._replies.pop(0) if self._replies else {"text": "(exhausted)"}
        if "fail" in reply:
            self.last_stats = {}
            raise RuntimeError(reply["fail"])
        text = reply["text"]
        words = text.split(" ")
        if "fail_after" in reply:
            # Reply::FailAfter: n deltas, then the connection drops.
            self.last_stats = {}
            for word in words[:reply["fail_after"]]:
                self.usage_limits.reserve_output_tokens(1)
                yield word + " "
            raise RuntimeError("connection reset mid-stream")
        self.last_stats = {"tokens": len(text.split()), "input_tokens": 1,
                           "tps": 1.0, "finish_reason": "stop"}
        if "stats" in reply:
            # Reply::WithStats: the stats replace the defaults whole.
            self.last_stats = dict(reply["stats"])
        for word in words:
            self.usage_limits.reserve_output_tokens(1)
            yield word + " "
        self.usage_limits.record_input_tokens(self._prompt)

    def advance_model(self):
        if self._position >= len(self._chain):
            return None
        self._position += 1
        return self._chain[self._position - 1]

    def chain_position(self):
        return self._position + 1, len(self._chain) + 1

    def model_description(self):
        return "fake" if self._position == 0 else self._chain[self._position - 1]

    def clear_stop(self):
        self._stopped = False

    def context_length(self):
        return self._window

    def replace_history_prefix(self, count, summary, *, role="user"):
        # GraphEngine's rewrite, without its I9 guard (the cut is planned
        # on round boundaries either way).
        self.history[:count] = [{"role": role, "content": summary}]
        return count

    def append_message(self, role, content, **stats):
        self.history.append({"role": role, "content": content})

    def count_prompt_tokens(self):
        return self._prompt

    def request_stop(self):
        self._stopped = True

    def stop_requested(self):
        return self._stopped


class Toolbox:
    def __init__(self, results: dict[str, str]):
        self.tools = {name: {} for name in results}
        self._results = results

    async def execute_tool_calls_async(self, tool_calls):
        out = []
        for tc in tool_calls:
            body = self._results.get(
                tc.function.name,
                json.dumps({"error": f"Tool '{tc.function.name}' is not registered."}),
            )
            out.append({"tool_call_id": tc.id, "name": tc.function.name, "content": body})
        return out


def plain(value):
    if isinstance(value, datetime):
        return None
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def record(spec: dict) -> list[dict]:
    engine = Engine(spec)
    tools = Toolbox(spec["tools"]) if spec.get("tools") is not None else None
    control = None
    if spec.get("stop") or spec.get("post"):
        control = RunControl("parity")
        for text, mode in spec.get("post", []):
            control.post(text, mode)
        if spec.get("stop"):
            control.request_stop(force=spec["stop"] == "force")
    compactor = None
    if spec.get("compactor") is not None:
        # The real Compactor; only the summary request is scripted.
        summary = spec["compactor"].get("summary", "the summary")
        settings = {k: v for k, v in spec["compactor"].items() if k != "summary"}
        compactor = Compactor(summarizer=lambda prompt: summary, **settings)
    loop = AgentLoop(
        engine, tools,
        max_rounds=spec.get("max_rounds", agent_loop_mod.DEFAULT_MAX_ROUNDS),
        transient_retries=spec.get("transient_retries", 3),
        control=control,
        compactor=compactor,
    )
    events = []
    for ev in loop.run("do the thing", {"max_tokens": 32}):
        body = plain(dataclasses.asdict(ev))
        body.pop("timestamp", None)
        events.append({"type": event_type(ev).value, **body})
    return events


def main() -> None:
    spec = json.loads((HERE / "scenarios.json").read_text(encoding="utf-8"))
    out = {s["name"]: record(s) for s in spec["scenarios"]}
    (HERE / "recorded.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8", newline="\n",
    )
    print(f"recorded {len(out)} scenarios")


if __name__ == "__main__":
    main()
