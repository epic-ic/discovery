"""The training rows and the fixed model inputs, under the names the brief uses.

The scored fold is already gone: this file loads what was written into the
sandbox, and what was written into the sandbox is what was left after the split.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent

df = pd.read_csv(HERE / "train.csv")

_arrays = np.load(HERE / "arrays.npz")

#: the model's age grid: 165 class lower edges in years
ages = _arrays["ages"]
#: (n_site, n_age) population fraction per age class, indexed by `site_i`
prop = _arrays["prop"]
#: (n_site, n_age) per-day rate of leaving an age class: ageing plus mortality
re = _arrays["re"]
#: (n_site, n_age) per-day EIR each age class experiences at the prior central EIR
eps = _arrays["eps"]

#: the same geometry `dmeq.age_grid` builds, as an attribute bag
grid = SimpleNamespace(
    years=_arrays["grid_years"],
    days=_arrays["grid_days"],
    widths=_arrays["grid_widths"],
    midpoints=_arrays["grid_midpoints"],
    ageing=_arrays["grid_ageing"],
    age20=int(_arrays["grid_age20"]),
)

__all__ = ["df", "ages", "prop", "grid", "re", "eps", "np", "pd"]
