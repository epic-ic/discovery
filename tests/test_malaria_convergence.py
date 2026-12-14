"""Diagnostics must expose vector coordinates that fail to mix, even when scalars look fine."""

import numpy as np

from examples.malaria.convergence import posterior_summary


def test_separated_eir_chains_are_visible_in_both_diagnostics():
    rng = np.random.default_rng(42)
    eir = rng.normal(4, 0.05, (8, 150, 2))
    eir[:2, :, 1] += 1.8
    draws = {"b0": rng.normal(0.5, 0.05, (8, 150)), "log_eir": eir}
    rows = {row["parameter"]: row for row in posterior_summary(draws)}
    assert set(rows) == {"b0", "log_eir[0]", "log_eir[1]"}
    assert rows["b0"]["rhat"] < 1.05
    assert rows["log_eir[0]"]["rhat_rank"] < 1.05
    assert rows["log_eir[1]"]["rhat"] > 3
    assert rows["log_eir[1]"]["rhat_rank"] > 1.4


def test_one_chain_has_undefined_rhat():
    rows = posterior_summary({"b0": np.arange(10)[None, :]})
    assert np.isnan(rows[0]["rhat"])
    assert np.isnan(rows[0]["rhat_rank"])
