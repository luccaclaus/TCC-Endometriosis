"""Regression test: a 1-array batch used to hang ComBat forever.

Run from the repository root:  pipeline/.venv/bin/python pipeline/tests/test_combat_guard.py
"""

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "pipeline")
from efs.combat import ComBat  # noqa: E402


def data(n_arrays: int, seed: int = 0) -> pd.DataFrame:
    return pd.DataFrame(np.random.default_rng(seed).normal(8, 1, size=(50, n_arrays)))


def raises(fn, text: str) -> bool:
    try:
        fn()
    except ValueError as e:
        return text in str(e)
    return False


cb = ComBat()
cb.fit(data(12), ["a"] * 6 + ["b"] * 6, pd.DataFrame({"label": [0, 1] * 6}))
assert raises(lambda: cb.apply(data(1, seed=1), ["c"]), "at least 2 arrays"), "unseen 1-array batch"
assert raises(
    lambda: ComBat().fit(data(7), ["a"] * 6 + ["b"], pd.DataFrame({"label": [0, 1, 0, 1, 0, 1, 1]})),
    "at least 2 arrays",
), "1-array training batch"
print("OK: 1-array batches raise ValueError instead of hanging")
