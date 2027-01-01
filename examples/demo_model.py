# Copyright (c) 2026 opticsWolf
# SPDX-License-Identifier: AGPL-3.0-only

"""A stand-in model for trying Silk's workflows: no key, no download, no cost.

    python demo_model.py [PORT]

It serves the OpenAI chat API on http://127.0.0.1:8765/v1 and answers from a
script: the text streams at a readable pace, and the tools an agent offers are
really called. What it writes means nothing; it is there so that the nodes and
panels have something to show. The model name picks the part it plays:

    demo-chat        answers in Markdown
    demo-coder       reads a folder, then asks to write NOTES.md
    demo-planner     makes a plan and works through it
    demo-lead        hands work to every worker it finds, then sums up
    demo-researcher  a worker
    demo-writer      a worker
    demo-judge       answers PASS

Ask any of them something with "long" in it for a long answer (to try Stop),
with "diagram" for a drawing, or with "fail" for a server error. The coder shows
the project's chart when asked for a "picture". Each of them says how many
pictures came with a message (set Pictures to Yes on the model node first).
"""

import json
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODELS = ["demo-chat", "demo-coder", "demo-planner", "demo-lead", "demo-researcher", "demo-writer", "demo-judge"]
WORDS_A_SECOND = 28

CHAT = """Here is a short answer with a bit of everything, so you can judge how it reads.

**The idea in one line:** a graph is a program you can see.

1. Values flow from left to right along the wires.
2. A node runs when what it reads has changed.
3. An agent runs when something *presses* it.

| Part | What it does |
|---|---|
| Model | generates the text |
| ToolSet | says what the agent may use |
| Role | says who it is |

```python
def weave(threads):
    return " ".join(sorted(threads))
```

Ask me for something *long* to try the Stop button."""

DIAGRAM = """This is how a question travels:

```mermaid
flowchart LR
    You -->|asks| Prompt --> Agent
    Agent -->|reads| Tools
    Tools --> Agent
    Agent -->|writes| Transcript
```

The drawing appears once the block is complete."""

RESEARCH = """Three findings:

- Most people read the first line of a panel and skip the rest.
- Colour is noticed before text, so it should mean one thing only.
- Waiting feels shorter when something visibly moves.

Confidence: medium. I did not check any source, because I am a stand-in."""

WRITING = """**Draft**

A good tool stays quiet until it is needed. It shows what is running, what is waiting for you, and what
went wrong, in that order. Everything else can be one click away."""

PLAN = """Here is a plan. I was given no plan tools, so it is text only:

- [ ] Read the folder
- [ ] Collect the open points
- [ ] Write the summary"""

NOTES = "# Notes\n\nWritten by the demo agent.\n\n- The folder was read first.\n- This file needed your approval.\n"


def text_of(content):
    """A message's text: a string, or the text parts of a list."""
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content or ""


def asks_for(word, ask):
    """Whether a short message has *word* in it (a judge's long prompt may hold any word)."""
    return len(ask) < 80 and word in ask.lower()


def turn(messages):
    """The last request, and the tool results that came after it."""
    ask, results = "", []
    for m in messages:
        if m.get("role") == "user":
            if text_of(m.get("content")).startswith("The pictures from the tool results"):
                continue  # what a tool showed, not a new question
            ask, results = text_of(m.get("content")), []
        elif m.get("role") == "tool":
            results.append(text_of(m.get("content")))
    return ask, results


def pictures_in(messages):
    """How many pictures came with the last message that has any."""
    for m in reversed(messages):
        content = m.get("content")
        if m.get("role") == "user" and isinstance(content, list):
            return sum(1 for p in content if isinstance(p, dict) and p.get("type") == "image_url")
        if m.get("role") == "user":
            break
    return 0


def workers_in(text):
    """The names in `list_workers`' answer."""
    return list(dict.fromkeys(re.findall(r'"(?:name|worker)"\s*:\s*"([^"]+)"', text)))


def call(name, **arguments):
    return {"name": name, "arguments": arguments}


def reply(model, messages, tools):
    """What to say, and the tools to call after it: (text, [calls])."""
    ask, results = turn(messages)
    step = len(results)
    if asks_for("long", ask):
        return "\n\n".join(f"{i}. {WRITING}" for i in range(1, 13)), []
    if model == "demo-judge":
        return "PASS", []
    seen = pictures_in(messages)
    if asks_for("picture", ask) and model == "demo-coder" and "view_file" in tools and step == 0:
        return "I'll open both.", [call("view_file", path="week.png"), call("view_file", path="flow.svg")]
    if seen or "[picture:" in ask or (asks_for("picture", ask) and step):
        got = f"{seen} picture{'s' if seen != 1 else ''} came with it." if seen else (
            "Silk told me about a picture and did not send it: **Pictures** on the model node decides that.")
        return got + "\n\nI am a script and cannot look at it. A real model would describe it here.", []
    if asks_for("diagram", ask):
        return DIAGRAM, []
    if model == "demo-coder" and "list_directory" in tools:
        if step == 0:
            return "I'll look at the folder first.", [call("list_directory", path=".")]
        if step == 1 and "read_file" in tools:
            return "There is a readme. Let me read it.", [call("read_file", path="README.md")]
        if step == 2 and "write_file" in tools:
            return "I'd like to save what I found.", [call("write_file", path="NOTES.md", content=NOTES)]
        denied = any(w in results[-1].lower() for w in ("denied", "not allowed", "refused"))
        if denied:
            return "All right, I left the folder as it was. Here is what I found instead:\n\n" + RESEARCH, []
        return "Done. I read the folder and its readme, and the notes are in `NOTES.md`.", []
    if model == "demo-planner" and "plan_start" in tools:
        if step == 0:
            tasks = [{"title": t} for t in ("Read the folder", "Collect the open points", "Write the summary")]
            return "I'll start with a plan.", [
                call("plan_start", goal="Tidy the demo project", acceptance=["A summary exists"], tasks=tasks)
            ]
        if step == 1:
            return "Now the first task.", [call("list_directory", path=".")] if "list_directory" in tools else []
        if step == 2:
            return "And how the plan stands.", [call("plan_view")] if "plan_view" in tools else []
        return "The plan has three tasks. The first is done; the other two are waiting for you to say go.", []
    if model == "demo-planner":
        return PLAN, []
    if model == "demo-lead" and "list_workers" in tools:
        if step == 0:
            return "Let me see who is on the team.", [call("list_workers")]
        if step == 1:
            names = workers_in(results[0]) or ["researcher", "writer"]
            jobs = [{"worker": n, "task": f"Your part of: {ask[:200]}"} for n in names]
            return f"I'll ask {' and '.join(names)} at the same time.", [call("delegate_parallel", tasks=jobs)]
        return "Both parts are in. **Summary:** show what runs, what waits and what failed, in that order.", []
    if model == "demo-researcher":
        return RESEARCH, []
    if model == "demo-writer":
        return WRITING, []
    if "in one line" in ask.lower():
        return "One line about " + ask.strip().splitlines()[-1][:60] + ".", []
    return CHAT, []


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def send_json(self, body, code=200):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            rows = [{"id": m, "object": "model", "owned_by": "demo", "context_length": 32768} for m in MODELS]
            self.send_json({"object": "list", "data": rows})
        else:
            self.send_json({"error": {"message": "not here"}}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if not self.path.rstrip("/").endswith("/chat/completions"):
            return self.send_json({"error": {"message": "not here"}}, 404)
        model = body.get("model", "demo-chat")
        messages = body.get("messages", [])
        tools = {t.get("function", {}).get("name") for t in body.get("tools") or []}
        print(f"{model}: {len(messages)} messages, tools: {", ".join(sorted(filter(None, tools))) or "none"}", flush=True)
        if asks_for("fail", turn(messages)[0]):
            return self.send_json({"error": {"message": "the demo model was asked to fail"}}, 500)
        text, calls = reply(model, messages, tools)
        calls = [
            {
                "index": i,
                "id": f"call_{len(messages)}_{i}",
                "type": "function",
                "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])},
            }
            for i, c in enumerate(calls)
        ]
        finish = "tool_calls" if calls else "stop"
        read = sum(len(text_of(m.get("content"))) for m in messages) // 4
        usage = {"prompt_tokens": read, "completion_tokens": len(text) // 4, "total_tokens": read + len(text) // 4}
        if not body.get("stream"):
            message = {"role": "assistant", "content": text}
            if calls:
                message["tool_calls"] = [{k: v for k, v in c.items() if k != "index"} for c in calls]
            choice = {"index": 0, "message": message, "finish_reason": finish}
            return self.send_json({"id": "demo", "object": "chat.completion", "model": model,
                                   "choices": [choice], "usage": usage})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        def push(delta, finish_reason=None, **more):
            choices = [{"index": 0, "delta": delta, "finish_reason": finish_reason}]
            row = {"id": "demo", "object": "chat.completion.chunk", "model": model, "choices": choices, **more}
            self.wfile.write(f"data: {json.dumps(row)}\n\n".encode())
            self.wfile.flush()

        try:
            push({"role": "assistant", "content": ""})
            for piece in re.findall(r"\S+\s*", text):
                push({"content": piece})
                time.sleep(1 / WORDS_A_SECOND)
            if calls:
                push({"tool_calls": calls})
            push({}, finish, usage=usage)
            self.wfile.write(b"data: [DONE]\n\n")
        except OSError:
            pass  # the run was stopped


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    print(f"Demo model on http://127.0.0.1:{port}/v1  (Ctrl+C ends it)")
    try:
        ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
