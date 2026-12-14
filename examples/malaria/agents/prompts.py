"""Render the agent's instructions and the scripts injected into its sandbox.

Edit prose and Python in ``templates/``. Deadline and gate settings use explicit
sentinels so Python braces survive rendering unchanged.
"""

import argparse
from pathlib import Path

from examples.malaria.__main__ import FIT_MINUTES
from examples.malaria.fit import Budget
from examples.malaria.initial import BRIEF

TEMPLATES = Path(__file__).with_name("templates")
ROLE = (TEMPLATES / "role.md").read_text()
TASK = (TEMPLATES / "task.md").read_text()
DATA_DOC = (TEMPLATES / "data.md").read_text()
LOADER = (TEMPLATES / "load.py").read_text()
CHECK = (TEMPLATES / "check.py.tmpl").read_text()


def check_script() -> str:
    """`CHECK` with the runner's own gate settings written into it."""
    budget = Budget()
    return (
        CHECK.replace("@@SITE@@", str(budget.gate_site))
        .replace("@@DRAWS@@", str(budget.gate_draws))
        .replace("@@SEED@@", str(budget.seed))
        .replace("@@INC_MAX@@", repr(budget.inc_max))
    )


def brief(settings: argparse.Namespace, summary: str) -> str:
    """`initial.BRIEF`, formatted with the numbers `__main__` formats it with.

    Duplicated argument by argument rather than imported as a formatted string,
    because the two arms have to be told the same thing and the only way to see
    that they are is for the call to look like the other call. If `__main__`
    grows a field here, this fails loudly at `KeyError` rather than quietly
    telling one arm less than the other.
    """
    return BRIEF.format(
        table=summary,
        study=settings.n_studies,
        chains=settings.chains,
        warmup=settings.warmup,
        samples=settings.samples,
        minutes=FIT_MINUTES,
        inc_max=Budget.inc_max,
    )


def role(settings: argparse.Namespace) -> str:
    """`ROLE`, with the deadline the runner will actually enforce written into it.

    Taken from `--session-timeout` rather than restated, so the number the agent
    is told and the number that kills it cannot drift apart.

    A sentinel rather than `str.format`, for the reason `initial.SKELETON` gives:
    what is spliced around it is Python, and Python is full of braces.
    """
    return ROLE.replace("@@MINUTES@@", f"{settings.session_timeout / 60.0:.0f}")


def task(names: str, *, feedback: bool = False) -> str:
    """The user turn, with a feedback instruction only when a pack is supplied."""
    note = "\n\nWhat earlier rounds found is in `feedback/FEEDBACK.md`: read it first." if feedback else ""
    return TASK.format(names=names, feedback=note) + "\n"


def data_doc(description: str) -> str:
    """Explain the training namespace shared with the i.i.d. arm."""
    return DATA_DOC.format(description=description)
