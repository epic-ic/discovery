"""Draw model proposals using isolated coding agents.

    uv run python -m examples.malaria.codex --out runs/beat/r03 --history runs/beat
    uv run python -m examples.malaria.opencode --out runs/beat/r02 --history runs/beat

Implementation lives in ``agents/``: prompts and injected script templates,
sandbox construction, CLI harnesses, transcripts, and proposal collection.
See ``agents/README.md`` for the experiment's isolation and validation design.
"""

import argparse
import asyncio
import os
import shutil
from pathlib import Path

from examples.malaria import data
from examples.malaria.agents.harness import DEFAULT_MODELS, SESSION_TIMEOUTS, run, version
from examples.malaria.agents.opencode import OPENCODE_CONFIG, OUTPUT_LIMIT, local
from examples.malaria.agents.proposals import collect
from examples.malaria.agents.sandbox import build, sandboxes
from examples.malaria.agents.transcripts import write_lines
from examples.malaria.fit import Budget
from examples.malaria.initial import START_NAMES, TARGETS

#: Neutral paths keep the project name out of the harness's working-directory prompt.
SANDBOX_ROOT = Path(os.environ.get("AGENTIC_SANDBOX", "/tmp/mx"))


def options(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="examples.malaria.agentic", description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("runs_agentic/01-claude/curves-griffin"),
        help="two levels under the sweep root, so sweep.py finds it",
    )
    parser.add_argument("--agents", type=int, default=8, help="proposals drawn, one agent each")
    parser.add_argument("--target", default="curves", choices=TARGETS)
    parser.add_argument("--start", default="griffin", choices=START_NAMES)

    harness = parser.add_argument_group("coding harness")
    harness.add_argument("--cli", default="claude")
    harness.add_argument(
        "--model",
        default=None,
        help="pinned alias or full id; the id it resolves to is what round.json records. "
        f"Defaults to {DEFAULT_MODELS}, or for opencode to whatever the server serves",
    )
    harness.add_argument(
        "--auth",
        default="api-key" if os.environ.get("ANTHROPIC_API_KEY") else "session",
        choices=("api-key", "session"),
        help="api-key uses --bare (stronger isolation); session uses --safe-mode",
    )
    harness.add_argument(
        "--sandbox",
        type=Path,
        default=None,
        help=f"neutral root for the agents' directories (default under {SANDBOX_ROOT})",
    )
    harness.add_argument("--concurrency", type=int, default=4, help="agents running at once")
    harness.add_argument(
        "--session-timeout",
        type=float,
        default=None,
        help=f"seconds one agent may take, and what it is told; defaults to {SESSION_TIMEOUTS}",
    )
    harness.add_argument(
        "--reasoning-effort", default="high", help="codex only: model_reasoning_effort; '' for the model's default"
    )
    harness.add_argument("--max-budget-usd", type=float, default=5.0, help="0 to leave it unbounded")
    harness.add_argument("--keep", action="store_true", help="do not clear the sandbox root first")

    server = parser.add_argument_group("local server, --cli opencode only")
    server.add_argument(
        "--url",
        default=os.environ.get("DISCOVERY_URL"),
        help="OpenAI-compatible base url, e.g. http://127.0.0.1:8001/v1 [$DISCOVERY_URL]",
    )
    server.add_argument(
        "--api-key-env",
        default="LLM_API_KEY",
        help="the variable holding the server's key; '' for a server without one",
    )
    server.add_argument(
        "--context-limit",
        type=int,
        default=None,
        help="tokens one request may use; defaults to what the server reports per slot",
    )
    server.add_argument(
        "--output-limit",
        type=int,
        default=None,
        help=f"tokens one reply may use; defaults to opencode.json's, else {OUTPUT_LIMIT}",
    )
    server.add_argument(
        "--opencode-config",
        default=str(OPENCODE_CONFIG),
        help="the opencode.json each agent's config is built from; '' for none",
    )
    server.add_argument(
        "--variant", default="max", help="the opencode.json reasoning variant to run with; '' for the model's default"
    )
    server.add_argument(
        "--reasoning-field",
        default="reasoning_content",
        help="the message field a reasoning model streams its thinking in; '' for none",
    )

    inputs = parser.add_argument_group("what the brief describes")
    inputs.add_argument("--table", default=str(data.DEFAULT_TABLE))
    inputs.add_argument("--eir-priors", default=str(data.DEFAULT_EIR_PRIORS))
    inputs.add_argument("--mortality", default=data.DEFAULT_MORTALITY)
    inputs.add_argument("--splits", default=",".join(data.SPLITS))
    inputs.add_argument("--holdout-seed", type=int, default=42)
    inputs.add_argument("--n-studies", type=int, default=3)
    inputs.add_argument("--warmup", type=int, default=Budget.warmup)
    inputs.add_argument("--samples", type=int, default=Budget.samples)
    inputs.add_argument("--chains", type=int, default=Budget.chains)

    previous = parser.add_argument_group("what earlier rounds found")
    previous.add_argument(
        "--history",
        type=Path,
        nargs="*",
        default=[],
        help="fitted rounds, or directories above them, to build feedback/ from. "
        "Training-fold numbers only; rounds fitted under another split are skipped",
    )
    previous.add_argument(
        "--feedback-top", type=int, default=8, help="candidates given a directory of their own in feedback/"
    )

    phases = parser.add_argument_group("phases")
    phases.add_argument("--build-only", action="store_true", help="write the sandboxes and stop")
    phases.add_argument(
        "--collect-only", action="store_true", help="validate sandboxes an earlier run left, without running anything"
    )

    settings = parser.parse_args(argv)
    settings.splits = tuple(s.strip() for s in settings.splits.split(",") if s.strip())
    if unknown := set(settings.splits) - set(data.SPLITS):
        raise SystemExit(f"unknown split(s) {sorted(unknown)}; expected some of {list(data.SPLITS)}")
    if settings.model is None and settings.cli != "opencode":
        settings.model = DEFAULT_MODELS.get(settings.cli, DEFAULT_MODELS["claude"])
    if settings.session_timeout is None:
        settings.session_timeout = SESSION_TIMEOUTS.get(settings.cli, SESSION_TIMEOUTS["claude"])
    if settings.sandbox is None:
        settings.sandbox = SANDBOX_ROOT / f"{settings.target[:1]}{settings.start[:1]}-{os.getpid():05d}"
    settings.clean = not settings.keep
    return settings


async def main(argv: list[str] | None = None) -> int:
    settings = options(argv)
    if settings.cli == "claude" and settings.auth == "api-key" and not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("--auth api-key needs ANTHROPIC_API_KEY; use --auth session to use the normal login")
    if shutil.which(settings.cli) is None:
        raise SystemExit(f"no {settings.cli!r} on PATH")
    if settings.cli == "opencode" and not settings.collect_only:
        local(settings)

    out = settings.out
    print(f"target  {settings.target}")
    print(f"start   {settings.start}")
    print(f"model   {settings.model} via {settings.cli} ({version(settings.cli) or 'unknown version'})")
    print(f"split   {data.label(settings.splits[0], settings.holdout_seed, settings.n_studies)}")

    if settings.collect_only:
        paths = sandboxes(settings.sandbox, settings.agents)
        missing = [p for p in paths if not p.exists()]
        if missing:
            raise SystemExit(f"--collect-only found no sandbox at {missing[0]}")
    else:
        paths = build(settings)
        print(f"built   {len(paths)} sandboxes under {settings.sandbox}")
        if settings.build_only:
            return 0

    sessions: list[dict] = []
    if not settings.collect_only:
        sessions = await run(settings, paths, out / "sessions")
        write_lines(out / "sessions.jsonl", sessions)

    collect(settings, paths, out, sessions)
    print()
    print(f"fit it here:    uv run python -m examples.malaria --proposals {out / 'proposals'} --out {out}")
    print(f"or on Slurm:    examples/malaria/slurm/remote.sh submit {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
