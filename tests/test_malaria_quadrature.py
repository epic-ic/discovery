"""Changing the grid preserves proposals and requires a separate refit directory."""

import ast
import json

import numpy as np
import pytest

from examples.malaria import initial
from examples.malaria.quadrature import assignments, main, node_count, refresh


def legacy_source():
    source = initial.STARTS["curves", "griffin"]
    lines = source.splitlines(keepends=True)
    for name, node in sorted(assignments(source).items(), key=lambda item: -item[1].lineno):
        value = tuple(range(10))  # distinct old constants; only the upgrade is tested here
        lines[node.lineno - 1:node.end_lineno] = [f"{name} = (\n" + ",\n".join(map(str, value)) + ",\n)\n"]
    return "".join(lines)


@pytest.mark.parametrize("target", initial.TARGETS)
def test_starts_use_the_exact_msinf_default_grid(target):
    from msinf.curves import DEFAULT_HET_NODES, het_quadrature

    source = initial.STARTS[target, "griffin"]
    nodes = assignments(source)
    assert node_count(source) == DEFAULT_HET_NODES == 40
    for name, expected in zip(("GH_NODES", "GH_WEIGHTS"), het_quadrature(DEFAULT_HET_NODES), strict=True):
        np.testing.assert_array_equal(ast.literal_eval(nodes[name].value), expected)


def test_upgrade_preserves_original_files_and_mechanisms(tmp_path):
    source = legacy_source()
    original = tmp_path / "original"
    original.mkdir()
    (original / "0000-griffin.py").write_text(source)
    (original / "round.json").write_text(json.dumps({"target": "curves", "start": "griffin"}))
    destination = tmp_path / "refit"
    main([str(original), "--out", str(destination)])
    assert (original / "0000-griffin.py").read_text() == source
    upgraded = (destination / "0000-griffin.py").read_text()
    assert node_count(upgraded) == 40
    from examples.malaria.feedback import mechanism_digest

    assert mechanism_digest(upgraded) == mechanism_digest(source)
    assert json.loads((destination / "round.json").read_text())["het_nodes"] == 40
    with pytest.raises(FileExistsError):
        main([str(original), "--out", str(destination)])


def test_computed_constants_require_manual_review():
    with pytest.raises(ValueError):
        refresh("GH_NODES = compute_nodes()\nGH_WEIGHTS = (1.,)\n")
