"""Validate agent-written blocks and collect proposals into a fit-ready round."""

import argparse
import json
import time
from pathlib import Path

from discovery.model import Model, parse_blocks

from examples.malaria.initial import STARTS

from .harness import HARNESSES, TOOLS, version
from .transcripts import conversation, opencode_usage, outside_workspace, write_lines


class ProposalError(ValueError):
    """A session that produced nothing that could be spliced onto the parent."""


def validate(parent: Model, path: Path) -> tuple[Model, dict]:
    """Splice one agent's `proposal.py` onto the parent, or say why it cannot be.

    The parent is the source of everything outside the markers, always. What the
    agent wrote is read for block bodies and for nothing else, so an agent that
    rewrote the likelihood, deleted a gate or renamed a function the harness calls
    has changed nothing -- the edit simply does not survive the splice. That an
    agent tried is recorded, because it is a fact about this arm and one the
    i.i.d. arm could not have exhibited.
    """
    note = {
        "tampered": (path / "model.py").read_text() != parent.source,
        "proposal": (path / "proposal.py").exists(),
    }
    if not note["proposal"]:
        raise ProposalError("the agent wrote no proposal.py")
    text = (path / "proposal.py").read_text()
    bodies = parse_blocks(text)
    if not bodies:
        raise ProposalError("proposal.py contains no @discovery blocks")
    known = {block.name for block in parent.blocks}
    if unknown := set(bodies) - known:
        raise ProposalError(f"proposal.py names unknown block(s) {sorted(unknown)}")
    candidate = parent.substitute(bodies)
    if candidate.source == parent.source:
        raise ProposalError("the proposal is identical to the model it started from")
    try:
        compile(candidate.source, "<candidate>", "exec")
    except SyntaxError as error:
        raise ProposalError(f"the spliced candidate does not parse: {error}") from error
    note["blocks"] = sorted(bodies)
    return candidate, note


def collect(settings: argparse.Namespace, paths: list[Path], out: Path, sessions: list[dict]) -> int:
    """Turn N finished sandboxes into a round `__main__ --proposals` can fit.

    Same layout `__main__.save` writes: `0000-<parent>.py` is the model every
    agent was given, unmodified, and every kept proposal follows it in agent
    order. Beside it go the three records that make the round auditable --
    the conversations, the failures, and what each draw cost.
    """
    parent = Model(STARTS[(settings.target, settings.start)])
    directory = out / "proposals"
    directory.mkdir(parents=True, exist_ok=True)
    for old in directory.glob("*.py"):
        old.unlink()
    (directory / f"0000-{settings.start}.py").write_text(parent.source)

    by_agent = {record["agent"]: record for record in sessions}
    kept: list[dict] = []
    failed: list[dict] = []
    records: list[dict] = []
    usages: list[dict] = []
    index = 0
    resolved: str | None = None

    for agent, path in enumerate(paths):
        session_record = by_agent.get(agent, {})
        log = Path(session_record.get("log", out / "sessions" / f"a{agent:02d}.jsonl"))
        turns, usage = conversation(log)
        if settings.cli == "opencode":
            usage |= opencode_usage(path, usage.get("session_id"))
        outside = outside_workspace(turns, path)
        if outside:
            usage["outside_workspace"] = outside
        resolved = usage.get("model") or resolved
        error: str | None = None
        note: dict = {}
        try:
            candidate, note = validate(parent, path)
        except ProposalError as failure:
            error = f"{type(failure).__name__}: {failure}"
        except Exception as failure:  # a sandbox that is not there, an unreadable file
            error = f"{type(failure).__name__}: {failure}"
        else:
            index += 1
            (directory / f"{index:04d}-{settings.start}.py").write_text(candidate.source)
            kept.append({"agent": agent, "candidate": index})

        if error is not None:
            failed.append(
                {
                    "start": settings.start,
                    "agent": agent,
                    "error": error,
                    "reply": (path / "proposal.py").read_text() if (path / "proposal.py").exists() else None,
                    "session": session_record.get("error"),
                    "exchange": turns,
                }
            )
        records.append(
            {
                "start": settings.start,
                "agent": agent,
                "ok": error is None,
                "candidate": index if error is None else None,
                "error": error,
                "tampered": note.get("tampered"),
                "blocks": note.get("blocks"),
                "transcript": turns,
                "outside_workspace": outside or None,
            }
        )
        usages.append(
            {
                "agent": agent,
                "ok": error is None,
                "seconds": session_record.get("seconds"),
                "returncode": session_record.get("returncode"),
                **usage,
            }
        )

    write_lines(out / "transcripts.jsonl", records)
    write_lines(out / "usage.jsonl", usages)
    if failed:
        write_lines(out / "failures.jsonl", failed)

    (directory / "round.json").write_text(
        json.dumps(
            {
                "target": settings.target,
                "start": settings.start,
                # what `sweep.py` prints as the model behind the round: the id the
                # server actually resolved, not the alias asked for, because an
                # alias moves and a round has to say what drew it.
                "llm_model": resolved or settings.model,
                "requested_model": settings.model,
                "harness": HARNESSES.get(settings.cli, "claude-code"),
                # `message.model` comes back as the alias itself -- a first-party
                # session reports `claude-opus-5`, not a dated id -- so what
                # actually pins this round is the alias, the CLI version and the
                # day it was drawn, together.
                "drawn_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "cli_version": version(settings.cli),
                "tools": TOOLS,
                "auth": {"codex": "subscription", "opencode": "server"}.get(settings.cli, settings.auth),
                # where a local server was reached and what it was told it could
                # hold, since neither is in the model id
                "server": settings.url if settings.cli == "opencode" else None,
                "context_limit": settings.context_limit if settings.cli == "opencode" else None,
                "variant": settings.variant if settings.cli == "opencode" else None,
                "reasoning_effort": settings.reasoning_effort if settings.cli == "codex" else None,
                "session_timeout": settings.session_timeout,
                # the rounds the agents' feedback/ was built from; `<out>/feedback`
                # is the pack itself
                "history": [str(path) for path in settings.history],
                "agents": settings.agents,
                "analysis": True,
                "tool_budget": None,
                "temperature": None,
                "top_p": None,
                "top_k": None,
                "max_tokens": None,
                "thinking_token_budget": None,
                "candidates": index + 1,
                "tampered": sum(1 for r in records if r.get("tampered")),
            },
            indent=2,
        )
        + "\n"
    )
    print(f"  {len(kept)}/{len(paths)} proposals validated -> {directory}")
    if tampered := sum(1 for r in records if r.get("tampered")):
        print(f"  {tampered} agent(s) edited model.py; the edits did not survive the splice")
    return index
