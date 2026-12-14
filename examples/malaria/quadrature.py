"""Render msinf's heterogeneity quadrature into standalone candidate source.

Upgrade saved proposals into a new directory before refitting:

    python -m examples.malaria.quadrature runs/beat/r06/proposals --out runs/beat/r06-het40/proposals

Archived samples must always be scored with their original source.
"""

import argparse
import ast
import json
from pathlib import Path


def constants() -> str:
    """Literal tuples from msinf's default grid, with no runtime dependency in the candidate."""
    from msinf.curves import DEFAULT_HET_NODES, het_quadrature

    nodes, weights = het_quadrature(DEFAULT_HET_NODES)
    return (
        f"#: {DEFAULT_HET_NODES}-point Gauss-Hermite quadrature over log-normal biting heterogeneity.\n"
        f"GH_NODES = {tuple(map(float, nodes))!r}\n"
        f"GH_WEIGHTS = {tuple(map(float, weights))!r}"
    )


def assignments(source: str) -> dict:
    return {
        node.targets[0].id: node
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id in {"GH_NODES", "GH_WEIGHTS"}
    }


def node_count(source: str) -> int | None:
    """The embedded node count, if this source declares literal quadrature constants."""
    try:
        return len(ast.literal_eval(assignments(source)["GH_NODES"].value))
    except (KeyError, ValueError, TypeError, SyntaxError):
        return None


def refresh(source: str) -> str:
    """Replace only the two fixed constants; preserve every proposed mechanism and prior."""
    old = assignments(source)
    new = constants()
    values = assignments(new)
    if set(old) != set(values):
        raise ValueError("source must declare literal GH_NODES and GH_WEIGHTS")
    lines = source.splitlines(keepends=True)
    replacements = new.splitlines(keepends=True)
    for name, node in sorted(old.items(), key=lambda item: -item[1].lineno):
        ast.literal_eval(node.value)  # reject computed or otherwise unfamiliar constants
        if node.col_offset or lines[node.end_lineno - 1][node.end_col_offset:].strip():
            raise ValueError("quadrature assignments must occupy separate lines")
        value = values[name]
        lines[node.lineno - 1:node.end_lineno] = replacements[value.lineno - 1:value.end_lineno]
        if not lines[node.lineno - 1].endswith("\n"):
            lines[node.lineno - 1] += "\n"
    count = len(ast.literal_eval(values["GH_NODES"].value))
    return "".join(lines).replace("#: 10-point Gauss-Hermite quadrature", f"#: {count}-point Gauss-Hermite quadrature")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("proposals", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    settings = parser.parse_args(argv)
    paths = sorted(settings.proposals.glob("*.py"))
    if not paths:
        parser.error("no proposal sources found")
    sources = {path.name: refresh(path.read_text()) for path in paths}
    meta_path = settings.proposals / "round.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    settings.out.mkdir(parents=True, exist_ok=False)
    for name, source in sources.items():
        (settings.out / name).write_text(source)
    meta |= {"quadrature_updated_from": str(settings.proposals), "het_nodes": node_count(next(iter(sources.values())))}
    (settings.out / "round.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Prepared {len(sources)} proposals at {settings.out}; refit to obtain new samples.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
