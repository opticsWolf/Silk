# Changelog

## 0.7.6 (2027-01-02)

### Added

- **Coding agents get Silk's tools.** Wire a ToolSet into `silk.acp_agent` and
  the coding agent is given those tools over a local MCP server. Every call
  runs in Silk's ToolBox with the role and its ceiling, permissions, hooks,
  approvals and time limits; questions appear in Decisions, Stop cancels a
  waiting call, and long calls send MCP progress. A small stdio bridge in the
  plugin authenticates to a local-only listener with a fresh per-session secret
  that is never logged or saved in the graph. The port and secret end with the
  session. `ask_user` works over that tool server too: the question waits in
  Decisions, pauses the run's work clock and never fills the Allow/Deny control.
- **A coding agent can be a team worker.** The new `silk.acp_worker` node
  describes one external coding agent and adds it to a team's worker chain
  (`workers_in` to `workers`), with a name and description. It runs nothing on
  its own: it never starts a program or opens a tool-server port, and because
  it is a native node Weave evaluates it without anyone pressing Run, so an
  Orchestrator or coding-agent lead sees the coding agent on its roster. A
  missing or duplicate name and unfit settings show in its status line and
  leave the chain unchanged. A delegated worker gets a fresh process and
  session, its own folder chosen from the node workspace, toolset workspace,
  lead workspace and `cwd` (differing own and toolset workspaces are refused),
  role instructions ahead of its first prompt, a visible folder in its status,
  and its process is closed when the delegation ends. The same worker never
  runs twice at once; different workers run in parallel. Its questions carry
  the worker's chain. `silk.acp_agent` itself now only runs the coding agent:
  it has no worker switch, worker name, description, `workers_in` or `workers`
  output, and Run always runs it.
- **A coding agent can lead a team.** `silk.acp_agent` takes a `team` roster of
  workers it may give tasks to, a nesting depth (`max_depth`) and a shared
  `budget`; it lists and delegates to them over its MCP tool server, passes its
  workspace to them, and keeps their questions under the team's decision chain.
  Reported token use counts against the shared budget;
  ACP sends one context-token count (not separate input and output totals), so
  it is counted against the token cap or caps the budget sets, and when an agent
  reports none the status says so instead of inventing numbers. The `role` input
  limits Silk tools, their risk ceiling and hooks; it does not limit the coding
  agent's own tools, which follow `approval`.
- **Agents can ask you a question.** The new `ask_user` tool lets an agent ask
  for a typed answer or a choice when it cannot find out itself. It is low
  risk, read-only, never asks for approval, and is ticked by default in a new
  ToolBox; ToolSet and Role can tick it too. A question waits in Decisions
  without ending the run, and a stop withdraws it. A declined or unanswered
  question is never treated as a yes to anything, and only an answer from a
  host that announced it supports typed answers is asked at all. An older host
  never receives a question. A question is not cut by the five-minute tool
  limit: like delegation, it may wait up to a day for a person, and Stop still
  ends the wait at once. While an approval or a question is open, the node
  shows it is waiting — its Decisions display names the question and its
  progress says so — and clears both when it is answered, declined, withdrawn
  or stopped; a question never appears as an Allow/Deny approval control.
  Inside a coding agent it is answered over the MCP tool server. OpenCode 2.1.4
  cuts a single local MCP call after 12 hours (its execution limit; progress
  notifications are sent but do not reset it), so a question asked from
  OpenCode is cut then, before Silk's own 24-hour wait ends.
- **Nodes carry their titles into a run, and worker runs have unique ids.** A
  host may send `$title` beside `$uid`; it is cleaned, bounded and shown only,
  never used to find a node, worker or run, and an old host's missing title
  falls back to the agent or worker name. The chain shown on an approval or
  question names each titled node, from the root through each delegated worker.
  A worker run is now `delegate-<parent run id>-<worker>`, so two teams can run
  the same worker side by side and Stop reaches only the right one. An approval
  or question raised by a delegated worker belongs to the nearest node above
  it, so the lead node shows waiting and filtering the Decisions list by that
  node includes the worker's request.
- **Tools have risk levels.** Every tool is *low*, *medium* or *high* risk.
  By default a tool follows its approval floor: read-only is low, writing
  files and reaching the web are medium, running programs and loading code
  are high. Where that is wrong the tool says so: committing and creating a
  branch, formatting, report-only checks and delegation are low;
  `cargo_check`, `cargo_build`, `cargo_test`, `cargo_clippy` and `git_fetch`
  are medium; `git_push`, `run_python` and the Maturin builds are high. The
  tool lists in ToolBox, ToolSet and Role show the risk beside each name,
  and a question about a tool shows its risk.
- **You decide what runs without asking.** The ToolBox has a new setting
  *Runs without asking*: *Nothing*, *Low risk* (the default) or *Medium risk*,
  which includes low. A Role follows its ToolBox or sets its own level. The
  setting alone changes nothing: the first call it covers asks you in Decisions
  whether it may hold for this project, and you can allow it once, for the run
  or always, and withdraw it later in the grants list. After a no, the run asks
  about each call as before. High risk, loading code and tools that always ask
  (such as `git_push`) are never covered. The Role's ceiling, file permissions
  and hooks apply to every call as before. With *Low risk*, handing a task to a
  worker, formatting, report-only checks, commits and new branches pass.
  Graphs saved before have the default.
- **A Role's *Highest risk* ceiling is enforced.** Tools above the ceiling
  are not offered to the model, and a call to one is refused with
  `role_denied` naming the tool's risk and the ceiling, without asking you
  and without running. Ticking a tool or *Every tool of the ToolSet* does not
  lift the ceiling. An empty ceiling means no ceiling as before. A saved
  ceiling this version does not know is treated as low, never as no ceiling,
  and the Role status says so. The Role status also counts and names the
  chosen tools above the ceiling, as far as its four lines allow. An
  Orchestrator worker follows its own Role from the canvas; the caller's
  ceiling is not passed down. Risk does not change when you are asked: a
  low-risk commit still asks like any other tool that changes files.
- **MCP tools reach every agent.** The Agent, Orchestrator workers and Sub Agent
  mount the wired MCP servers through one shared path. A server's resources and
  prompts are offered by default, unless switched off in the Aggregator.
- **An MCP tools row in tick lists.** ToolBox, ToolSet and Role have a fixed
  *MCP tools* row (`mcp:*`) that covers every tool of the wired MCP servers that
  the Aggregator lets through. A saved `server__tool` name counts too, allow-all
  includes MCP tools, and a deny list wins. Ticks no connected server has are
  kept and reported instead of being lost. The Aggregator's status lists the
  live tool names and the saved ticks no connected server has.
- **The Sub Agent works with tools.** It mounts its toolset's tools, roots,
  permissions, hooks, workspace and MCP tools; its role narrows what is offered
  and its own `max_rounds` wins over the node control; the status line counts
  the tools really mounted. Approvals reach the person like the Agent's when the
  host runs the turn detached, and a turn with nobody to ask refuses clearly.
  One session runs one turn at a time, and time a question waits for a person
  does not count against the turn's work limit.

### Changed

- **Room for long tasks.** An agent run may take 100 rounds (was 16), and a Role
  or Sub Agent can be set to as many as 1000. A coding agent may work for two
  hours (was ten minutes). Cargo check, build, test and lint, and the Maturin
  builds, may take an hour (was 10 to 15 minutes); the pencil beside cargo and
  maturin in the Toolchain node has a *Time limit*. Stop works as before. Saved
  graphs keep the numbers they were saved with.
- **Old graphs with a saved *Highest risk* now lose tools above it.** Before
  this version the setting was saved and shown but never enforced. A saved
  ceiling now hides the tools above it and refuses calls to them, so an old
  graph capped at low or medium may offer fewer tools than it did.

### Fixed

- **A resumed download no longer follows redirects unchecked.** With
  `resume: true`, `web_download` asked for the rest of the file in a way that
  did not check where a redirect led, so a public address could have reached a
  private one. It now continues only from the address itself and otherwise
  downloads again over the checked path. A reply for another part of the file
  is no longer appended either.
- **Coding agents see Silk's tools on their first prompt.** A new, resumed or
  forked session waits up to 15 seconds for its agent to connect and list its
  tools; once the agent has listed them, it waits only about two seconds for the
  refresh after the server announces a change, so an agent that lists once and
  ignores the notification still starts soon. The status says the agent did not
  connect only when no list arrived at all, and an agent that never connects
  does not fail the run. When a kept session's toolset, role ceiling,
  permissions, workspace or team changes, the old tool server is closed and the
  session is reopened with the new one (`session/load`, or a new session that
  receives the conversation as text), so a lowered ceiling hides the tool and
  refuses calls on the next run.
- **A kept coding-agent session follows the current run.** A reused lead's
  delegation tools read that run's stream and shared budget, and workers spend a
  fresh budget on each run.
- **Delegated coding agents stop on every cut.** Cancelling a tool call through
  MCP `notifications/cancelled`, a closed tool bridge, a time cut or a dropped
  single or parallel delegation aborts the worker's program, tool server and
  workspace turn; the same shutdown also closes a worker whose `Arc` is still
  held elsewhere.
- **Stop keeps the coding agent's process and session.** Stop still cancels the
  running turn and its waiting tool calls, but the kept connection serves the
  next run; a failed turn still drops it.
- **Tool events stream while a call runs and drain on every exit**, including
  Stop, cancel and a closed bridge.
- **Coding-agent questions and approvals carry the panel's chain.** A coding
  agent's own ACP permission requests and Silk tool calls (including `ask_user`)
  start from the leading run's decision chain and add the worker's label — its
  node title when it has one, else its name. A model lead and a coding-agent
  worker use the same unique run id and refusal message as a wholly Silk team,
  and the lead node shows waiting while its coding-agent worker asks.
- **A parallel delegation keeps the other answers when one worker fails.** A
  worker that fails or is cut is reported in its place as
  `worker:\nworker failed: ...` or `worker:\nworker was cut: ...`, while the
  other workers finish and keep their answers in the order asked.
- **The same worker cannot run twice at once on one team.** A second
  delegation to a worker already running is refused with a clear message
  naming the worker, instead of being given the first run's id and racing it.
  Two different teams may still run the same worker at the same time.
- **A lead no longer gives up on a worker after five minutes.** Delegated tasks
  ran under the general tool limit, also while the worker waited for your answer.
- **An MCP server that was still starting is no longer lost.** The MCP Server
  node handed on nothing while its server was connecting and was not computed
  again, so agents never saw the tools. It now waits up to ten seconds for the
  outcome and always hands the server on; a run uses what is up by then and
  says which server is missing.
- **Orchestrator workers can ask you.** A worker tool that needs permission now
  asks like the Agent's. Before, the call was refused.
- **Orchestrator workers obey their toolset's own permissions.** A worker uses
  the file permissions of its toolset instead of an unrestricted default.
- **A missing MCP server no longer stops a run.** A starting server gets a short
  wait; a missing one is skipped and the status line names the server and why.
  Notes about a duplicate server id, a tool-name clash or what a server can
  reach are shown to the person.
- **An MCP tool never replaces an existing Silk tool.** A name Silk already uses
  stays in place and the status line says so.

## 0.7.5 (2027-01-01)

### Added

- **Hooks run.** What a ToolBox or a Role ticks under Hooks now acts on every
  agent and worker that uses it:
  - *Hide secrets* masks keys, tokens and passwords in tool results, before the
    model sees them. A tool call that would write the mask back is refused, so
    the real value cannot be lost.
  - *Log tool calls*, *Time tool calls* and *Sum up each run* report to the
    Hook Monitor.
  - *Limit tool calls* refuses calls past a number for each run. It is off
    until you tick it.
- A pencil beside a hook opens its settings. This needs a Weave with settings
  for the entries of a tick list.
- **Toolchains reach the agents.** The tools of a Toolchain node that is wired
  into a ToolBox (Cargo, Git, Python, Ruff, mypy, Radon, Maturin, the Weave
  linter) are now handed to its agents and workers. Until now they were probed
  and then left out. A ToolSet and a Role can tick them one by one, under
  *Toolchains*.
- **You decide what agents may do with a toolchain.** The pencil beside a
  toolchain switches each of its commands on or off. For Git it also sets the
  allowed remotes (`origin`), the branches that may be pushed, and the protected
  ones (`main` and `master`), which are never pushed. An agent is not shown a
  command that is off, reads the limits in the tool's description, and is
  refused past them before you are asked.
- **Cargo tools choose what to build.** `cargo_check`, `cargo_build`,
  `cargo_test` and `cargo_clippy` take `package` (or `workspace`), `features`,
  `all_features`, `no_default_features`, `locked` and `target_dir`;
  `cargo_fmt` takes `package` and `workspace` (or its `--all`). A `target_dir`
  remembers which project it belongs to and refuses another project's folder
  or unmarked cargo output, unless it is the project's default `target`.
- **Git tools for agents.** Craie's read tools `code_git_diff`,
  `code_git_branches`, `code_git_head` and `code_git_is_clean`, and
  plan/apply tools for `code_branch_create` and `code_commit`; an older Craie
  says it needs a newer Craie instead of showing an RPC error. A new `git`
  toolchain pack adds `git_fetch` and `git_push`, always pushing only the
  chosen branch as `refs/heads/<branch>:refs/heads/<branch>` with no force,
  delete, tag or mirror options. A push has to name its branch, so the question
  says what goes out. Creating a branch and committing ask like any other tool
  that changes files; push always asks, stores no grant, and is refused when
  nobody can answer. Creating a branch and committing need a newer Craie, and
  creating a branch also `allow_write = true` under `[git]` in the project's
  `.coderadar.toml`.
- **Workspace node and git worktrees.** `silk.workspace` makes a git worktree
  for a branch, shows its branch, changed files, unmerged commits and size, and
  hands its folder and `silk_workspace` value to ToolBox and coding agents. One
  shared worktree lets agent runs take turns on their own branches, committing
  leftovers to the branch they were made on; Work in parallel gives each branch
  its own worktree instead. Smaller builds writes a marked cargo settings file
  for the worktree container.
- **Agents and the Orchestrator work in a workspace.** `silk.agent`,
  `silk.orchestrator` (and its workers), `silk.acp_agent`, `silk.toolbox` and
  `silk.toolset` carry a workspace, taking a shared worktree's turn and using
  its folder as the working root.
- **Safe removal.** Remove refuses a worktree with uncommitted or unmerged
  work; Force remove opens a decision for the person at the window, is refused
  to agent tools, and rechecks what would be lost before removing. Also delete
  the branch deletes the branch with it. A worktree that another program still
  has open stays as it is. An agent's conversation is kept with the project, so
  it is still there when the worktree is gone.

### Changed

- **Programs start faster on Windows.** Starting a tool, a git command or a
  helper took about a quarter of a second longer than needed on a PC with
  many programs open.
- The list shows only the hooks that run. A saved graph that names another one
  still loads, and the name is ignored.
- **The question about a program shows what it is given.** Before, it named the
  arguments only. Python code is shown and asked about every time.

### Fixed

- A tool you untick in a ToolBox is no longer handed on by a ToolSet that takes
  every tool of the ToolBox.
- A failed tool call stays marked as failed in Transcript after the run ends.

## 0.7.4 (2027-01-01)

### Added

- **Claude Code and OpenCode as agents in a graph.** The ACP Agent node has a
  choice of Claude Code, OpenCode, Silk or a program of your own. The first two
  use the login you already have.
- **Permissions** on that node: ask me first, allow file edits, only plan, or
  the agent's own settings. The choice is set in the agent before every turn.
  When it cannot be set, the run ends instead of allowing more.
- **The ACP Agent works with the panels.** Its words and tool calls appear in
  Transcript while it works. Its questions are in Decisions. Messages, Stop
  and Clear work from Prompt and Run Queue. A message sent meanwhile is
  answered next; one that interrupts ends the current turn first.
- **It remembers.** A saved graph opens the agent's session again. When the
  agent no longer has it, the node says so.
- **Fork and rewind a conversation.** Any message can start a fork, which knows
  only what came before it. Rewind makes the agent forget what came after;
  files it changed stay as they are. Claude Code continues exactly at that
  point. OpenCode gets the conversation so far as text in a new session.
- **The agent's own models and settings.** Prompt lists what Claude Code and
  OpenCode offer, before the first run too, and the choice holds from the next
  message on.
- **Context use**: how much of the model's context a conversation takes.
- The example `09-coding-agents`.

### Changed

- **The ACP Agent runs when you press Run** or send it a message, not whenever
  a setting changes. The same prompt twice asks twice.
- Its default agent is Claude Code. A saved graph that started another program
  needs Custom under Agent.
- The time limit counts work only, not the time a question waits for you.
- `events` carries the same events as the Agent node's.

### Fixed

- **Allow and Deny reach the agent.** Silk answered with names of its own, which
  other agents refused, so nothing could ever be allowed.
- Programs installed by npm start on Windows, and arguments may have spaces
  when they are in double quotes.
- A program that never answers is closed when the node gives up waiting.
- **Chat Display shows the conversation.** Agents never sent it a finished turn,
  so it stayed empty or showed a user without words. Clear on an agent now
  empties it too.
- A message shows in Transcript before its agent has started.

## 0.7.3 (2027-01-01)

### Added

- **Pictures.** A person can send pictures and text files with a prompt, and
  `read_file`, `view_file` and MCP tools answer with the picture a file holds.
  The transcript shows them. The bytes are files in the project's
  `.silk/pictures`, never in the text or the graph.
- **Pictures** on Model, Model Endpoint and the OpenCode nodes: whether the
  model gets them. Automatic goes by the model's name; a model that does not
  read pictures is told their name and size. A request carries at most the ten
  newest. An SVG goes to every model as its text.

### Changed

- **Longer nodes are grouped.** 31 of the 50 nodes have separator lines or
  headings between their settings, in the node and in its panels: "Model",
  "Resources" and "KV cache" in the GGUF loader, for example. Saved graphs open
  as before.

- **The agent node says what the agent does**, and the raw data under it is gone:
  the call that waits for an answer from Agent and Orchestrator, the tools'
  details from ToolBox, ToolSet and MCP Aggregator.

### Fixed

- **The first message to an agent is answered.** An agent with a prompt of
  its own ran that prompt instead, and the message stayed in the queue.
- **A message queued during a run is answered** when the current answer is
  done, in the same run. After a stop or a limit it goes out with the next
  run.
- **Three nodes no longer hide an error.** The document, Excel and JATS
  converters say which result file they could not read instead of giving an
  empty text. MCP Server refuses a value on `mcp_in` that is no MCP bundle
  instead of dropping the servers before it. Plan Viewer refuses a `root` that
  is not text instead of showing the plan of the root before.

## 0.7.2 (2026-12-24)

### Fixed

- **Weave loads Silk again.** Weave checks every declaration a plugin serves
  and refuses the whole set on one error; Silk's 50 had 102. They now name
  their provider and module themselves, list the files, network, secrets, GPU
  and programs each node uses, and declare which buttons do something.
- The manifest asks for `secrets` and `gpu`, which the nodes already used, so
  a person is asked for them before the set loads.

### Added

- CI runs Weave's own `weave-lint` over what the plugin serves
  (`cargo run -p silk-weave --example declarations`).

## 0.7.1 (2026-12-23)

### Fixed

- Boxed `silk_okf::Error::BrocartRpc`'s `data` payload to stay under Clippy's
  `result_large_err` threshold on Linux CI.
- Allowed the `opticsWolf/Weave` git source in `deny.toml` and added an
  `xtask pins` check for unlisted git sources.

### Added

- GitHub Actions release workflow (`.github/workflows/release.yml`) building
  and publishing `silk-weave-plugin` zip archives and `SHA256SUMS` for
  Windows, Linux and macOS.

## 0.7.0 (2026-12-22)

### Added

- **Weave service plugin:** `silk-weave` and `silk-weave-plugin` serve Silk as a
  Weave service plugin on `weave-node 2.0` and `weave-plugin 1.3`. The set
  declares 21 Silk port types and 50 documented `weave-declaration-2` kinds,
  answers `silk.*` RPC including the `weave-agent-ui 1.0-draft` methods, serves
  4 KiB BLAKE3-addressed previews and bounded 256 KiB `blob.get` chunks, and
  streams detached compute output at 30 Hz with byte-exact coalescing.
- **Native code toolbox:** 28 `code_*` tools over direct `craie.*` RPC, with
  `Control` and `Stdio` dual transports, plan-before-apply mutations and
  per-tool contract schemas from the vendored `craie-rpc-1` contract.
- **Runtime knowledge integration:** Brocart knowledge tools are wired into
  `SilkRuntime`, with a shared loopback `embroider` host, the Canette session
  store, and plugin manifest requirements for Craie, Embroider, Bobine and
  Brocart.

### Changed

- Repinned `weave-node` and `weave-contracts` from a Weave commit to the
  `v0.3.0` release tag.
- Bumped the workspace and `silk-weave-plugin` manifest to `0.7.0`.
- Updated Silk's node documentation and catalog to the `weave-declaration-2`
  format, with rich declarations, aliases, summaries and per-kind effects.

### Removed

- Deleted the V6 Silk class table (`LEGACY_V6_CLASSES` and its helpers); V6
  class names are now unknown kinds with no migration aliases.
- Retired `silk-gpui`: Weave renders Silk's agent surfaces natively over
  `weave-agent-ui`, and `weave-silk` no longer links Silk's GUI views.
