# -*- coding: utf-8 -*-
"""Write ledgers with Python Silk for ``tests/python.rs`` to open.

Copyright (c) 2026 opticsWolf

SPDX-License-Identifier: AGPL-3.0-only

Runs Python's ``TaskLedger``, ``HistoryLedger`` and cost ledger into
``fixture/`` and writes what Python itself reads back from them to
``fixture/expected.json``. The Rust test copies the directory, opens the
files with ``silk-ledger`` and must read the same plan, history, turns and
spend (the M-S2 gate: "opens Python-written ledgers"). Re-run it whenever
Python's ledger model changes:

    python crates/silk-ledger/tests/python/record.py
"""

from __future__ import annotations

import dataclasses
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[4]), str(HERE.parents[6])]

from silk.functions import cost_ledger  # noqa: E402
from silk.functions.ledger import (  # noqa: E402
    HistoryLedger, LedgerRegistry, TaskLedger,
)

OUT = HERE / "fixture"


def canonical(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def main() -> None:
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)
    registry = LedgerRegistry()

    tasks = TaskLedger(OUT, registry=registry)
    tasks.start(goal="ship the lexer", acceptance=["tests pass"],
                tasks=[{"title": "tokenize"},
                       {"title": "unicode", "parent": "t1", "note": "ü and 漢"}],
                actor="planner", now="2026-11-29T10:00:00Z")
    tasks.claim_task(task_id="t1", actor="alice", now="2026-11-29T10:01:00Z")
    time.sleep(0.01)
    checkpoint = canonical(datetime.now(timezone.utc))
    time.sleep(0.01)
    tasks.add_task(title="parse", parent=None, note="", actor="alice",
                   now="2026-11-29T10:02:00Z", rationale="the parser is next")
    tasks.update_task(task_id="t2", status="in_progress", note="started",
                      actor="bob", now="2026-11-29T10:03:00Z")
    tasks.complete_task(task_id="t1", actor="alice",
                        now="2026-11-29T10:04:00Z", rationale="done")
    tasks.rescope_task(task_id="t3", new_title="parse later",
                       new_status="blocked", actor="bob",
                       now="2026-11-29T10:05:00Z", rationale="waiting on t2")
    tasks.revise_goal(new_text="ship the lexer and parser",
                      acceptance_add=["fast"], actor="planner",
                      now="2026-11-29T10:06:00Z", rationale="scope grew")

    history = HistoryLedger(OUT, registry=registry)
    history.start_run("r1", agent="coder", session="s1",
                      goal="fix the lexer", now="2026-11-29T11:00:00Z")
    history.record_turn("r1", index=0, role="user",
                        text="please fix the lexer bug",
                        now="2026-11-29T11:00:01Z")
    history.record_turn("r1", index=1, role="assistant",
                        text="the tokenizer drops unicode",
                        tools=["read"], files=["src/lex.rs"],
                        now="2026-11-29T11:00:02Z")
    history.record_turn("r1", index=2, role="assistant", text="patched it",
                        tools=["read", "write"], files=["src/lex.rs"],
                        now="2026-11-29T11:00:03Z")
    history.compacted("r1", dropped=[0], kept=2, rationale="squeeze",
                      now="2026-11-29T11:00:04Z")
    history.finish_run("r1", status="finished", summary="lexer fixed",
                       now="2026-11-29T11:00:05Z")

    spend = OUT / "spend.jsonl"
    cost_ledger.record_run(
        [{"model": "big", "backend": "api", "requests": 2,
          "input_tokens": 100, "output_tokens": 50, "cost": 0.25},
         {"model": "llama", "backend": "local", "requests": 1,
          "input_tokens": 10, "output_tokens": 5, "cost": None}],
        run_id="r1", agent="coder", elapsed_s=1.5, outcome="completed",
        path=spend,
    )

    expected = {
        "checkpoint": checkpoint,
        "plan": dataclasses.asdict(tasks.load()),
        "plan_at_checkpoint": dataclasses.asdict(
            tasks.load(as_of=datetime.fromisoformat(checkpoint.replace("Z", "+00:00")))),
        "history": tasks.history(),
        "run": history.run("r1"),
        "turns": history.turns("r1"),
        "turns_seen": history.turns("r1", include_superseded=False),
        "compactions": history.compactions("r1"),
        "touched": history.touched("r1"),
        "used": history.used("r1"),
        "recall": [hit["id"] for hit in history.recall("tokenizer unicode")],
        "spend": cost_ledger.read_lines(spend),
        "summary": cost_ledger.summarize(days=None, path=spend),
    }
    registry.close_all()
    (OUT / "expected.json").write_text(
        json.dumps(expected, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n".join(sorted(str(p.relative_to(OUT)) for p in OUT.rglob("*"))))


if __name__ == "__main__":
    main()
