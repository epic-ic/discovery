"""Per-coordinate R-hat, preserving the report's split convention beside ArviZ rank R-hat."""

import numpy as np

from examples.estimators import columns


def diagnostics(by_chain: dict) -> dict[str, dict[str, float]]:
    from arviz.stats.diagnostics import rhat
    from numpyro.diagnostics import split_gelman_rubin

    out = {}
    for name, draws in columns(by_chain, 2):
        valid = draws.shape[0] > 1 and draws.shape[1] >= 4
        out[name] = {
            "rhat": float(split_gelman_rubin(draws)) if valid else float("nan"),
            "rhat_rank": float(rhat(np.asarray(draws, dtype=float), method="rank")) if valid else float("nan"),
        }
    return out


def posterior_summary(by_chain: dict) -> list[dict]:
    """All sampled coordinates, including site EIRs and study treatment rates."""
    stats = diagnostics(by_chain)
    rows = []
    for name, draws in columns(by_chain, 2):
        q05, q50, q95 = np.quantile(draws, [0.05, 0.5, 0.95])
        rows.append({"parameter": name, "median": q50, "q05": q05, "q95": q95, **stats[name]})
    return rows
