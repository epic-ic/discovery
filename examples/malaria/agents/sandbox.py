"""Build independent coding-agent workspaces containing training rows only."""

import argparse
import os
import shutil
import subprocess
import sys
from hashlib import sha256
from importlib.metadata import version as installed
from pathlib import Path

import discovery.model
from discovery.model import Model

from examples.malaria import analysis as setup
from examples.malaria import data, feedback
from examples.malaria.initial import STARTS

from . import prompts

#: the agent's python, from PyPI, at the versions this project runs. jax and
#: numpyro so `check.py` runs the gates the runner runs, on the same numerics,
#: and so an agent can fit what it likes to the training rows.
BENCH_PACKAGES = ("numpy", "pandas", "jax", "jaxlib", "numpyro")

#: and `dmeq`, copied in rather than installed, because installing it from its
#: git source is slow and its pinned revision is whatever this environment holds.
#: Without it the sandbox cannot execute `model.py` at all: the file opens
#: `from dmeq import backend, default_parameters`, so an agent that wants to see
#: what the incumbent does has to reimplement it -- and then reasons about a
#: replica rather than about the model that will actually be fitted. Observed
#: doing exactly that, at a cost of twelve minutes and a silent risk of
#: optimising the wrong thing.
#:
#: msinf is not here, deliberately: see README.md for the isolation policy.
BENCH_MODULES = ("dmeq",)

#: single files copied into the venv beside dmeq, as `{path in site-packages:
#: source}`: the gates, and the block grammar `check.py` splices with -- the
#: same two files the runner and `collect` use, so a pass here is a pass there.
BENCH_FILES = {
    "gates.py": Path(__file__).resolve().parent.parent / "gates.py",
    "discovery/__init__.py": None,
    "discovery/model.py": Path(discovery.model.__file__),
}

#: where that interpreter lands in every sandbox, and what the agent is told to use
VENV = ".venv"


def sandboxes(root: Path, agents: int) -> list[Path]:
    """Where each agent works, in agent order."""
    return [root / f"a{agent:02d}" for agent in range(agents)]


def config_home(path: Path) -> Path:
    """One agent's private configuration directory, beside its sandbox rather than in it."""
    return path.parent / f"cfg-{path.name}"


def venv(path: Path) -> None:
    """Give one sandbox its own python: `BENCH_PACKAGES`, dmeq, the gates, and nothing else.

    Per agent rather than one shared between them: an agent has a shell, so a
    shared environment is a channel between agents -- one that installs a package
    or drops a file in `site-packages` changes what the others see. `uv` hardlinks
    from its cache, so eight of these cost about as much as one. Pinned to the
    versions this project runs, so the gates agree with the runner's to the bit.
    The stamp also carries a hash of what is copied in, so a kept sandbox picks
    up a change to the gates, the block grammar or dmeq without a reinstall.
    """
    target = path / VENV
    pins = [f"{name}=={installed(name)}" for name in BENCH_PACKAGES]
    copied = f"copied=={bench_digest()}"
    stamp = target / "bench.txt"
    recorded = stamp.read_text().split() if stamp.is_file() else []
    if recorded == [*pins, copied]:
        return
    if recorded[: len(pins)] != pins or len(recorded) not in (len(pins), len(pins) + 1):
        shutil.rmtree(target, ignore_errors=True)
        subprocess.run(["uv", "venv", "--quiet", "--python", sys.executable, str(target)], check=True)
        subprocess.run(
            ["uv", "pip", "install", "--quiet", "--python", str(target / "bin" / "python"), *pins], check=True
        )
    site = next(iter(target.glob("lib/python*/site-packages")))
    for name in BENCH_MODULES:
        # replaced whole, so a file dmeq no longer has does not linger
        shutil.rmtree(site / name, ignore_errors=True)
        shutil.copytree(module_dir(name), site / name, ignore=shutil.ignore_patterns("__pycache__"))
    for relative, source in BENCH_FILES.items():
        (site / relative).parent.mkdir(parents=True, exist_ok=True)
        (site / relative).write_text(source.read_text() if source else "")
    stamp.write_text("\n".join([*pins, copied]) + "\n")


def module_dir(name: str) -> Path:
    """Where one of `BENCH_MODULES` lives in this environment."""
    return Path(__import__(name).__file__).parent


def bench_digest() -> str:
    """A hash of everything `venv` copies in rather than installs."""
    hashed = sha256()
    for name in BENCH_MODULES:
        root = module_dir(name)
        for file in sorted(root.rglob("*")):
            if file.is_file() and "__pycache__" not in file.parts:
                hashed.update(f"{name}/{file.relative_to(root)}\0".encode() + file.read_bytes() + b"\0")
    for relative, source in BENCH_FILES.items():
        hashed.update(f"{relative}\0".encode() + (source.read_bytes() if source else b"") + b"\0")
    return hashed.hexdigest()[:16]


def arrays(settings: argparse.Namespace) -> dict:
    """The fixed model inputs, from the bench the i.i.d. arm reads.

    `analysis.build` is the function that owns the fold -- it draws the same
    split the fit will draw, through `msinf.splits`, and returns what is left.
    Calling it rather than re-deriving the training rows here is the whole
    guarantee that the sandbox cannot contain a scored row.
    """
    inputs = data.inputs(settings.table, settings.eir_priors, settings.mortality)
    os.environ["MALARIA_TABLE"] = str(inputs.table)
    os.environ["MALARIA_EIR_PRIORS"] = str(inputs.eir_priors)
    os.environ["MALARIA_MORTALITY"] = inputs.mortality or ""
    os.environ["MALARIA_SPLITS"] = ",".join(settings.splits)
    os.environ["MALARIA_HOLDOUT_SEED"] = str(settings.holdout_seed)
    os.environ["MALARIA_N_STUDIES"] = str(settings.n_studies)

    train, ages, prop, grid, re, eps = setup.build()
    return {
        "train": train,
        "npz": {
            "ages": ages,
            "prop": prop,
            "re": re,
            "eps": eps,
            "grid_years": grid.years,
            "grid_days": grid.days,
            "grid_widths": grid.widths,
            "grid_midpoints": grid.midpoints,
            "grid_ageing": grid.ageing,
            "grid_age20": grid.age20,
        },
        "summary": data.read(inputs.table),
    }


def history(settings: argparse.Namespace) -> Path | None:
    """The feedback pack from every round `--history` names, written beside this round.

    Once per round rather than per sandbox, and kept in `<out>/feedback` -- what
    the agents were shown is part of the record of what they did.
    """
    if not settings.history:
        return None
    pack = feedback.write(
        settings.history,
        settings.out / "feedback",
        split=data.label(settings.splits[0], settings.holdout_seed, settings.n_studies),
        top=settings.feedback_top,
        table=Path(settings.table),
    )
    print(f"feedback {pack}" if pack else "feedback none yet: no round under --history has been fitted")
    return pack


def build(settings: argparse.Namespace) -> list[Path]:
    """Write one sandbox per agent, and return them in agent order.

    Every sandbox is byte-identical apart from its path: the agents are meant to
    be N draws from one prompt, so anything that differed between them would be
    an intervention the i.i.d. arm never got.
    """
    import numpy as np

    parent = Model(STARTS[(settings.target, settings.start)])
    names = ", ".join(block.name for block in parent.blocks) or "(none)"
    built = arrays(settings)
    text = prompts.brief(settings, built["summary"])
    pack = history(settings)

    root = settings.sandbox
    if root.exists() and settings.clean:
        shutil.rmtree(root)
    made: list[Path] = []
    for path in sandboxes(root, settings.agents):
        (path / "data").mkdir(parents=True, exist_ok=True)
        (path / "model.py").write_text(parent.source)
        (path / "BRIEF.md").write_text(f"# What this model will be scored on\n\n{text}")
        (path / "DATA.md").write_text(prompts.data_doc(setup.DESCRIPTION))
        (path / "PROMPT.md").write_text(prompts.task(names, feedback=pack is not None))
        (path / "ROLE.md").write_text(prompts.role(settings) + "\n")
        built["train"].to_csv(path / "data" / "train.csv", index=False)
        np.savez(path / "data" / "arrays.npz", **built["npz"])
        (path / "data" / "load.py").write_text(prompts.LOADER)
        (path / "check.py").write_text(prompts.check_script())
        shutil.rmtree(path / "feedback", ignore_errors=True)
        if pack is not None:
            shutil.copytree(pack, path / "feedback")
        venv(path)
        # A stale proposal from an earlier attempt would be collected as this
        # round's answer, which is the one failure mode that would not announce
        # itself.
        (path / "proposal.py").unlink(missing_ok=True)
        made.append(path)
    return made
