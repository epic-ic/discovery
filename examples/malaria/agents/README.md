# Coding-agent proposals

The entry point remains `../agentic.py`, which parses options and runs the build,
run, and collect phases. The implementation is split by responsibility:

| File | Responsibility |
| --- | --- |
| `prompts.py` | Render the role, task, data description, brief, and injected scripts |
| `templates/` | Editable prompt prose and standalone sandbox scripts |
| `sandbox.py` | Build the training-only workspace and private Python environment |
| `harness.py` | Commands, environments, role delivery, timeouts, and concurrency |
| `opencode.py` | Local-server discovery and private OpenCode configuration |
| `transcripts.py` | Normalize streams, read usage, and audit workspace access |
| `proposals.py` | Validate rewritten blocks and collect a round for fitting |

Edit `templates/role.md`, `task.md`, or `data.md` to change the instructions.
`role.md` uses `@@MINUTES@@`; `task.md` uses `{names}` and `{feedback}`;
`data.md` uses `{description}`. `load.py` is copied verbatim, while
`check.py.tmpl` fills in `@@SITE@@`, `@@DRAWS@@`, `@@SEED@@`, and `@@INC_MAX@@`
from the runner's gate budget. Sentinels keep braces in Python examples intact.

Role delivery is part of each harness's configuration: Claude receives it through
`--append-system-prompt`, Codex receives it before the task on stdin, and OpenCode
reads it from its private global `AGENTS.md`. The task and role written to each
sandbox remain the record of what the agent was shown.

The same round, drawn by a coding agent instead of by a chat completion.

    uv run python -m examples.malaria.opencode --out runs/beat/r02 --history runs/beat
    uv run python -m examples.malaria.codex --out runs/beat/r03 --history runs/beat
    uv run python -m examples.malaria --proposals runs/beat/r02/proposals --out runs/beat/r02

`examples/README.md`, "Searching for a better model", has the whole loop,
cluster fits included.

Two halves, and this module is only the first. It draws N proposals against one
parent and writes them where `__main__.load` reads them, so the fitting, the
gates, the splits, the NUTS budget and the report are the *same code* the i.i.d.
arm goes through. Nothing about the evaluation is re-implemented here, and that
is the only reason the two arms are comparable at all.

What differs from `search.py` is the proposer, and only the proposer. There, N
samples come back from one request against a chat model. Here, N coding agents
each run in their own sandbox with a shell, a filesystem and the training rows,
and each writes a `proposal.py`. The draw is the same draw; the harness around it
is not.

## Isolation

An agent that can read this repository is not proposing a model, it is
remembering one -- `runs*/` holds every proposal a previous round made and
`wip_paper.pdf` holds the scores. So a sandbox is a fresh directory outside the
project, holding the parent model, the brief and the training rows and nothing
else. It is deliberately not a git repository: a worktree would carry the history
in with it.

The path itself is data. Claude Code's default system prompt states the working
directory, the environment and the git status, so a sandbox under
`.../projects/discovery/` names the project in the prompt before the agent has
read anything. Sandboxes therefore live under a neutral root and
`--exclude-dynamic-system-prompt-sections` moves what is left out of the cached
prefix.

Four more leaks are closed on the command line:

* `--bare` skips hooks, plugins, auto-memory and CLAUDE.md discovery, so this
  machine's notes about this project cannot reach the agent. It requires
  `ANTHROPIC_API_KEY` (OAuth and keychain are never read under `--bare`), which
  is why `--auth session` exists: it falls back to `--safe-mode`, which disables
  the same customisations but leaves authentication alone. `--bare` is the
  stronger isolation and the one to report.
* `--setting-sources ""` and a throwaway `CLAUDE_CONFIG_DIR` per agent, so no
  user, project or local settings file is read and no two agents share state.
* `--tools` names the toolset positively rather than denying one. It keeps
  `WebSearch` and `WebFetch` out -- the agent would otherwise find Griffin 2014,
  or this repository -- and, less obviously, it keeps `Task` out: an agent that
  can spawn subagents turns one draw into k draws and quietly breaks the outer
  count this arm is compared on.
* `--no-session-persistence`, so a round leaves nothing for the next one to
  resume.

`--cli opencode` drives a local OpenAI-compatible server through OpenCode V2,
and closes the same leaks differently, because its flags do not reach them:

* each agent gets a throwaway `HOME`, `XDG_CONFIG_HOME` and `XDG_DATA_HOME`
  beside its sandbox, holding the only `opencode.json` it reads and the session
  database. The `HOME` is not cosmetic: OpenCode loads skills from
  `~/.claude/skills` and `~/.agents/skills` whatever the config says.
* `OPENCODE_DISABLE_PROJECT_CONFIG=1`, so no `AGENTS.md` above the sandbox is
  read. `ROLE` goes in the per-agent global `AGENTS.md` instead, which is added
  after OpenCode's own system prompt -- the analogue of `--append-system-prompt`.
  An agent's `system` field would *replace* that prompt, which the other arms
  never do.
* `--standalone`, so every agent has a private server rather than sharing the
  user's background service, which owns sessions, configuration and tool
  execution.
* permission rules deny web fetch, web search, subagents, skills, questions and
  paths outside the sandbox. `--auto` approves anything left at `ask`, so a rule
  that only asked would be no rule at all. The shell is the exception: OpenCode
  infers a command's directories on a best-effort basis, and `cat /etc/hostname`
  was observed to pass. That is the same exposure Claude Code's `Bash` has here,
  and `outside_workspace` is the audit for both.

None of this touches the leak that cannot be closed: the model was pretrained on
the malaria literature. At `--start griffin` that is moot, since the incumbent is
handed over anyway. Anywhere else it is a caveat for the write-up, not a flag.

## What the agent is given, and what it is not

The brief is `initial.BRIEF`, formatted with the same numbers `__main__` formats
it with, so both arms are told the same thing about the fold, the fit budget, the
scoring and the gates. The data is `analysis.build()` -- the same training rows
the `--analysis` bench serves, with the scored fold already removed -- written
out as a CSV and an npz with a loader that binds the same names, alongside a
venv holding numpy, pandas, jax and numpyro.

This arm was first built to be *compared* with the i.i.d. one, and so was given
no gate checker, no way to fit and no results. The search is now for a better
model rather than a fair comparison, so it is given all three:

* `check.py`, which splices `proposal.py` onto `model.py` and runs `gates.check`
  exactly as the runner does, so no fit is spent on a candidate that a gate
  would have refused;
* jax and numpyro, so an agent can fit whatever it likes to the training rows;
* `feedback/`, written by `feedback.py` from every round already fitted
  (`--history`): the leaderboard, each candidate's fitted training rows, and why
  the failures failed.

One thing it is never given, whatever else changes: the held-out fold. Not its
rows, not any candidate's score on them, not a posterior or a picture from a fit
that saw them. The ranking is decided on 35 held-out units, and an agent that
could tune against them round after round would make that ranking mean nothing.
msinf stays out too -- it would point at the repository and its full table --
so an agent's own fits are its own, and only msinf's fit of the spliced
candidate is scored.

## Validation

The agent writes source, so it can edit outside the markers -- an i.i.d. proposer
can only claim to have. Nothing it writes is fitted as-is: `collect` takes the
block bodies out of `proposal.py` and splices them onto the parent, so the
likelihood, the observational model and the scoring scaffolding come from the
parent by construction. Whether the agent tampered with `model.py` is recorded
rather than punished; it is a fact about the arm worth reporting.

## Determinism

Neither `claude`, `codex` nor `opencode run` exposes temperature, top-p or a
seed, and batched serving would not honour a seed if they did. So the decode is
not a control here, it is a measurement: run the round, then compare the
proposals to each other.
`--agents 8` twice over the same parent is the diversity experiment, and
`usage.jsonl` is what says whether the two arms cost the same to draw.
