# The training rows

`data/load.py` binds the namespace below. From this directory:

    ./.venv/bin/python -c "import sys; sys.path.insert(0, 'data'); from load import *; print(df.head())"

or `from load import df, ages, prop, grid, re, eps, np, pd` in a script you put
anywhere in the sandbox. Everything is loaded from `data/train.csv` and
`data/arrays.npz`; nothing you do to the frame is written back.

{description}