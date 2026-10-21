"""Launch Claude Code, Codex, or OpenCode with the round's isolation policy.

Role delivery is harness-specific: Claude appends it to the system prompt,
Codex receives it before the task on stdin, and OpenCode reads a private AGENTS.md.
"""

import argparse
import asyncio
import json
import os
import subprocess
import time
from pathlib import Path

from .opencode import OPENCODE_PROVIDER, opencode_home
from .sandbox import config_home
from .transcripts import stepped

#: the tools an agent may use. An allowlist rather than a denylist, because what
#: this arm was allowed to do is a claim the write-up has to make precisely --
#: and because the absence of `Task` here is what keeps one draw one draw.
TOOLS = "Bash,Read,Write,Edit,Glob,Grep"

#: what `round.json` calls each CLI, which is what `frontier.py` reads an arm by
HARNESSES = {"claude": "claude-code", "codex": "codex-cli", "opencode": "opencode"}

#: how long one agent may run, by CLI. Hours for the local and subscription
#: models: the point now is to let them explore, and this is a guard against a
#: hung session rather than a budget. The agent is told the number.
SESSION_TIMEOUTS = {"claude": 3600.0, "codex": 14400.0, "opencode": 14400.0}

#: the model each subscription CLI draws on unless `--model` says otherwise.
#: OpenCode has none: it asks the local server what it serves.
DEFAULT_MODELS = {"claude": "claude-opus-5", "codex": "gpt-6-luna"}

#: how many times an OpenCode session that failed before its first model step is
#: started again. A standalone server occasionally reports the configured model
#: unavailable at startup; nothing has run in the sandbox by then, so a retry is
#: the same draw rather than a second one.
OPENCODE_RETRIES = 2


def command(settings: argparse.Namespace, path: Path) -> list[str]:
    """The argv for one agent, written beside its log so the paper can quote it.

    `--bare` and `--safe-mode` are the two isolation levels, and they differ in
    where authentication comes from rather than in what they disable: `--bare`
    reads `ANTHROPIC_API_KEY` only, `--safe-mode` leaves the normal login alone.
    Prefer `--bare`.
    """
    if settings.cli == "codex":
        effort = (
            ["-c", f"model_reasoning_effort={json.dumps(settings.reasoning_effort)}"]
            if settings.reasoning_effort
            else []
        )
        return [
            settings.cli,
            "exec",
            "--model",
            settings.model,
            *effort,
            "--cd",
            str(path),
            # The outer experiment environment provides process containment;
            # keep Codex unrestricted so it can execute the copied venv. The
            # no-cross-sandbox rule is explicit in ROLE.md and audited below.
            "--sandbox",
            "danger-full-access",
            "--skip-git-repo-check",
            "--ephemeral",
            "--ignore-user-config",
            "--ignore-rules",
            "--json",
        ]
    if settings.cli == "opencode":
        # The prompt is the message argument, which is how `opencode run` is
        # documented to take one. The model is passed although the config names
        # it too, so the argv says what was drawn without the config beside it.
        variant = f"#{settings.variant}" if settings.variant else ""
        return [
            settings.cli,
            "run",
            "--standalone",
            "--format",
            "json",
            "--auto",
            "--thinking",
            "--model",
            f"{OPENCODE_PROVIDER}/{settings.model}{variant}",
            (path / "PROMPT.md").read_text(),
        ]
    argv = [
        settings.cli,
        "-p",
        "--bare" if settings.auth == "api-key" else "--safe-mode",
        "--model",
        settings.model,
        "--setting-sources",
        "",
        "--strict-mcp-config",
        "--tools",
        TOOLS,
        "--append-system-prompt",
        (path / "ROLE.md").read_text(),
        "--exclude-dynamic-system-prompt-sections",
        "--no-session-persistence",
        "--dangerously-skip-permissions",
        "--output-format",
        "stream-json",
        "--verbose",
    ]
    if settings.max_budget_usd:
        argv += ["--max-budget-usd", str(settings.max_budget_usd)]
    return argv


def environment(settings: argparse.Namespace, path: Path) -> dict[str, str]:
    """The agent's environment: this machine's, minus anything about this project.

    `CLAUDE_CONFIG_DIR` is redirected under `--bare` so nothing in the real one is
    read and no two agents share a config. Under `--safe-mode` it is left where it
    is, because that is where the login lives -- the customisations are disabled
    by the flag instead.
    """
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE_", "MALARIA_", "DISCOVERY_"))}
    # The subprocess is started in the sandbox, but `PWD` and `OLDPWD` would
    # still name the directory this runner was launched from -- the project, in
    # an environment any `env` prints. OpenCode goes further and takes its
    # workspace from `PWD`: observed listing and writing into the repository
    # while its process sat in the sandbox.
    env.pop("OLDPWD", None)
    env["PWD"] = str(path)
    if settings.cli == "codex":
        return {k: v for k, v in env.items() if k not in {"OPENAI_API_KEY", "CODEX_API_KEY"}}
    if settings.cli == "opencode":
        home = opencode_home(settings, path)
        return env | {
            "HOME": str(home),
            "XDG_CONFIG_HOME": str(home / ".config"),
            "XDG_DATA_HOME": str(home / ".local" / "share"),
            "XDG_STATE_HOME": str(home / ".local" / "state"),
            # the cache holds the binaries OpenCode fetches for its tools, not
            # anything about a session, so it stays shared rather than being
            # fetched again by every agent
            "XDG_CACHE_HOME": os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache")),
            "OPENCODE_DISABLE_PROJECT_CONFIG": "1",
        }
    env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
    if settings.auth == "api-key":
        config = config_home(path)
        config.mkdir(parents=True, exist_ok=True)
        env["CLAUDE_CONFIG_DIR"] = str(config)
    return env


async def session(settings: argparse.Namespace, agent: int, path: Path, out: Path) -> dict:
    """Run one agent to completion and write its raw stream to `out`.

    Nothing is raised for an agent that fails: a session that crashed, timed out
    or never wrote a proposal costs that agent and nothing else, exactly as a
    malformed reply costs one sample of an i.i.d. batch.
    """
    argv = command(settings, path)
    # Beside the log and not in the sandbox: an agent reads what is in front of
    # it, and one that ran `cat command.txt` learned its own argv, its isolation
    # flags and the fact that it was in an experiment at all.
    (out / f"a{agent:02d}.command.txt").write_text("\n".join(argv) + "\n")
    prompt = stdin(settings, path)
    attempts = 1 + (OPENCODE_RETRIES if settings.cli == "opencode" else 0)
    started = time.perf_counter()
    log = out / f"a{agent:02d}.jsonl"
    for attempt in range(1, attempts + 1):
        with open(log, "w") as handle:
            process = await asyncio.create_subprocess_exec(
                *argv,
                cwd=path,
                env=environment(settings, path),
                stdin=asyncio.subprocess.PIPE,
                stdout=handle,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                _, stderr = await asyncio.wait_for(
                    process.communicate(prompt),
                    timeout=settings.session_timeout - (time.perf_counter() - started),
                )
            except asyncio.TimeoutError:
                process.kill()
                await process.wait()
                return {
                    "agent": agent,
                    "returncode": None,
                    "error": f"the session did not finish within {settings.session_timeout:.0f}s",
                    "seconds": time.perf_counter() - started,
                    "attempts": attempt,
                    "log": str(log),
                }
        if process.returncode == 0 or stepped(log):
            break
    return {
        "agent": agent,
        "returncode": process.returncode,
        "error": None if process.returncode == 0 else (stderr or b"").decode()[-3000:] or log.read_text()[-3000:],
        "seconds": time.perf_counter() - started,
        "attempts": attempt,
        "log": str(log),
    }


def stdin(settings: argparse.Namespace, path: Path) -> bytes:
    """What an agent is sent on stdin.

    OpenCode has its prompt in its argv and its role in `AGENTS.md`, and Claude
    has its role in `--append-system-prompt`. Codex has no flag for a role, and
    `ROLE.md` in the sandbox is read only by an agent that thinks to -- observed
    not to -- so its role goes ahead of the task: the budget, the isolation rule
    and `check.py` are not things to be found by chance.
    """
    if settings.cli == "opencode":
        return b""
    task = (path / "PROMPT.md").read_bytes()
    if settings.cli == "codex":
        return (path / "ROLE.md").read_bytes() + b"\n---\n\n" + task
    return task


async def run(settings: argparse.Namespace, paths: list[Path], out: Path) -> list[dict]:
    """Run every agent, at most `--concurrency` at once."""
    out.mkdir(parents=True, exist_ok=True)
    limit = asyncio.Semaphore(settings.concurrency)

    async def one(agent: int, path: Path) -> dict:
        async with limit:
            print(f"  agent {agent}: starting in {path}")
            result = await session(settings, agent, path, out)
            note = result["error"] or "ok"
            print(f"  agent {agent}: {note.splitlines()[0] if note else 'ok'} ({result['seconds']:.0f}s)")
            return result

    return list(await asyncio.gather(*(one(agent, path) for agent, path in enumerate(paths))))


def version(cli: str) -> str | None:
    """The coding harness's own version, which pins the round as much as the model does."""
    try:
        return (
            subprocess.run([cli, "--version"], capture_output=True, text=True, timeout=30, check=False).stdout.strip()
            or None
        )
    except (OSError, subprocess.SubprocessError):
        return None
