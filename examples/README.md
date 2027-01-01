# Silk example workflows

Nine Weave graphs that show Silk's nodes and panels at work. All but `08` run
against `demo_model.py`, a small scripted stand-in for a model: no key, no
download, and the same answers every time.

1. Start the demo model: `python demo_model.py` (it listens on port 8765).
2. Open a workflow in Weave with the Silk plugin loaded.
3. Press **Run** on the agent, or write to it in the **Prompt** panel.

| File | What it shows | Try |
|---|---|---|
| `00-all-nodes` | every Silk node, in six groups | look around |
| `01-first-chat` | one model, one agent | write "hello", then "something long" and press Stop |
| `02-assistant-with-tools` | tools in a project folder, with permission to write | Run, then Allow or Deny the file; then write "show me a picture", or attach one with the paper clip |
| `03-plan-and-progress` | a plan file and the nodes that watch it | Run the Planner |
| `04-team` | a lead that hands work to two workers | Run the Team Lead |
| `05-review-and-approve` | a draft, a judge and a person's yes | Run the Writer, then answer in Decisions |
| `06-many-answers` | one question over a list, and a debate | runs by itself; change the list |
| `07-documents-and-knowledge` | documents, a knowledge graph and a librarian | Run the Librarian |
| `08-local-model` | a model file on this computer | pick a `.gguf` file first |

`demo-project/` is the folder the agents read and write. `02`, `03` and `07` name
it by its full path and expect this repository in `C:/silk`. Is yours somewhere
else, pick your folder in the Project Folder node, in `02` also in File
Permissions, and in `07` in the document node.
