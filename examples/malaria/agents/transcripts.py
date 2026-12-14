"""Normalize harness streams, account for usage, and audit workspace access."""

import json
import posixpath
import re
import sqlite3
import sys
from contextlib import closing
from pathlib import Path, PurePosixPath

from .sandbox import config_home


def stepped(log: Path) -> bool:
    """Whether an OpenCode session got as far as asking the model anything.

    One that did not has left the sandbox as it found it, which is what makes
    starting it again the same draw.
    """
    return any(event.get("type") == "step_start" for event in events(log))


def events(log: Path) -> list[dict]:
    """A session's stream, one json object per line, skipping what is not one."""
    found = []
    if not log.exists():
        return found
    for line in log.read_text().splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            found.append(event)
    return found


def rendered(block: dict) -> str:
    """One content block of a stream-json message, as text.

    Tool calls and their results are kept rather than summarised away: for an
    agent they are most of what happened, and `transcripts.jsonl` exists so that
    a candidate can be traced back to what its author actually did.
    """
    kind = block.get("type")
    if kind == "text":
        return block.get("text", "")
    if kind == "thinking":
        return f"[thinking]\n{block.get('thinking', '')}"
    if kind == "tool_use":
        return f"[tool_use {block.get('name')}]\n{json.dumps(block.get('input', {}), default=str)}"
    if kind == "tool_result":
        content = block.get("content")
        if isinstance(content, list):
            content = "\n".join(part.get("text", "") for part in content if isinstance(part, dict))
        return f"[tool_result]\n{content}"
    return json.dumps(block, default=str)


def conversation(log: Path) -> tuple[list[dict], dict]:
    """One session's turns in `transcripts.jsonl`'s shape, and what it cost.

    The stream is the record; this is a reading of it that the existing tooling
    can join on. The raw file stays beside it, because a rendering is lossy and
    the cost of keeping both is a few megabytes.
    """
    turns: list[dict] = []
    usage: dict = {}
    resolved: str | None = None
    if not log.exists():
        return turns, usage
    for line in log.read_text().splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        kind = event.get("type")
        if "sessionID" in event:
            opencode(event, turns, usage)
            continue
        if kind == "error":
            turns.append({"role": "system", "content": json.dumps(event, default=str)})
            continue
        if kind == "item.completed":
            item = event.get("item") or {}
            if item.get("type") == "agent_message":
                turns.append({"role": "assistant", "content": item.get("text", "")})
            elif item.get("type") in {"command_execution", "file_change"}:
                turns.append({"role": "assistant", "content": json.dumps(item, default=str)})
            continue
        if kind == "turn.completed":
            usage = event.get("usage") or {}
            if event.get("model"):
                usage["model"] = event["model"]
            continue
        if kind in {"assistant", "user"}:
            message = event.get("message", {})
            resolved = message.get("model") or resolved
            content = message.get("content")
            if isinstance(content, list):
                content = "\n\n".join(rendered(block) for block in content if isinstance(block, dict))
            turns.append({"role": message.get("role", kind), "content": content or ""})
        elif kind == "result":
            counts = event.get("usage") or {}
            # Per model, because a session is not one model: the harness runs a
            # small one alongside for its own background work, and a claim about
            # what a draw cost has to say so rather than quietly attribute those
            # tokens to the proposer. `webSearchRequests` is in here too, and it
            # is the audit trail for the tool that is not in `TOOLS`: anything
            # other than zero means an agent reached the internet.
            per_model = event.get("modelUsage") or {}
            usage = {
                "input_tokens": counts.get("input_tokens"),
                "output_tokens": counts.get("output_tokens"),
                "cache_read_input_tokens": counts.get("cache_read_input_tokens"),
                "cache_creation_input_tokens": counts.get("cache_creation_input_tokens"),
                "total_cost_usd": event.get("total_cost_usd"),
                "duration_ms": event.get("duration_ms"),
                "duration_api_ms": event.get("duration_api_ms"),
                "num_turns": event.get("num_turns"),
                "is_error": event.get("is_error"),
                "subtype": event.get("subtype"),
                "model_usage": per_model,
                "web_searches": sum((m or {}).get("webSearchRequests", 0) for m in per_model.values()),
            }
    if resolved:
        usage["model"] = resolved
    return turns, usage


def opencode(event: dict, turns: list[dict], usage: dict) -> None:
    """Read one event of `opencode run --format json` into the turns and usage.

    A tool call and its result arrive as one `tool_use` event, completed or
    failed, and are split into the two turns the other harnesses produce. The
    token counts summed from `step_finish` are a floor rather than a total: the
    last step's event is not always emitted before the process exits, and
    `opencode_usage` replaces them with the session's own record where it can.
    """
    kind = event.get("type")
    part = event.get("part") or {}
    usage.setdefault("session_id", event["sessionID"])
    if kind == "text":
        turns.append({"role": "assistant", "content": part.get("text", "")})
    elif kind == "reasoning":
        turns.append({"role": "assistant", "content": f"[thinking]\n{part.get('text', '')}"})
    elif kind == "tool_use":
        state = part.get("state") or {}
        call = json.dumps(state.get("input", {}), default=str)
        turns.append({"role": "assistant", "content": f"[tool_use {part.get('tool')}]\n{call}"})
        result = state.get("output") if state.get("status") == "completed" else state.get("error")
        turns.append({"role": "user", "content": f"[tool_result {state.get('status')}]\n{result}"})
    elif kind == "step_finish":
        tokens = part.get("tokens") or {}
        cache = tokens.get("cache") or {}
        for key, value in (
            ("input_tokens", tokens.get("input")),
            ("output_tokens", tokens.get("output")),
            ("reasoning_tokens", tokens.get("reasoning")),
            ("cache_read_input_tokens", cache.get("read")),
            ("cache_creation_input_tokens", cache.get("write")),
        ):
            usage[key] = usage.get(key, 0) + (value or 0)
        usage["num_turns"] = usage.get("num_turns", 0) + 1
        usage["usage_source"] = "stream"
    elif kind == "error":
        turns.append({"role": "system", "content": json.dumps(event.get("error"), default=str)})


def opencode_usage(path: Path, session: str | None) -> dict:
    """What one OpenCode session cost and which model served it, from its database.

    The database is the agent's own, under the `XDG_DATA_HOME` beside its
    sandbox, so the session is the only one in it that matters. `session_v2` is
    OpenCode's internal table rather than a documented interface, so anything
    unexpected here leaves the stream's floor in place instead of failing the
    round.
    """
    database = config_home(path) / ".local" / "share" / "opencode" / "opencode.db"
    if session is None or not database.exists():
        return {}
    try:
        with closing(sqlite3.connect(f"file:{database}?mode=ro", uri=True)) as db:
            row = db.execute(
                "select model, cost, tokens_input, tokens_output, tokens_reasoning, "
                "tokens_cache_read, tokens_cache_write from session_v2 where id = ?",
                (session,),
            ).fetchone()
        model = json.loads(row[0]).get("id") if row and row[0] else None
    except (sqlite3.Error, ValueError, AttributeError):
        return {}
    if row is None:
        return {}
    found = {
        "total_cost_usd": row[1],
        "input_tokens": row[2],
        "output_tokens": row[3],
        "reasoning_tokens": row[4],
        "cache_read_input_tokens": row[5],
        "cache_creation_input_tokens": row[6],
        "usage_source": "opencode.db",
    }
    if model:
        found["model"] = model
    return found


#: an absolute path under `/tmp` or `/home`, up to the first character no
#: path in a transcript is likely to contain
WATCHED = re.compile(r"(?<![\w.~-])/(?:tmp|home)/[^\s'\"`,;()\[\]{}<>|]*")


def outside_workspace(turns: list[dict], path: Path) -> list[str]:
    """Return transcript lines that name paths outside this agent's sandbox.

    Each path is compared as a path, not as text, so `a01` does not vouch for
    `a010`. The interpreter's own installation is not counted: a traceback
    through the standard library names it without the agent having gone there.
    """
    allowed = {path.absolute(), path.resolve(), Path(sys.base_prefix), Path(sys.base_prefix).resolve()}
    suspicious: list[str] = []
    for turn in turns:
        content = str(turn.get("content", ""))
        for line in content.splitlines():
            for token in WATCHED.findall(line):
                named = PurePosixPath(posixpath.normpath(token.rstrip(".:")))
                if not any(named.is_relative_to(root) for root in allowed):
                    suspicious.append(line[:1000])
                    break
    return suspicious


def write_lines(path: Path, records: list[dict]) -> Path:
    """One json object per line, the shape the rest of the example reads."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as handle:
        for record in records:
            json.dump(record, handle, default=str)
            handle.write("\n")
    return path
