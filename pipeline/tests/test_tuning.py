"""Tuning inside the fold: the inner CV must pick from the defined grids, and
nothing about the test arrays' labels may reach the model. The second check flips every test label
and requires byte-identical scores: if any label-dependent step (ComBat, selectors, bags, inner CV)
saw a test label, the scores would move.

Run from the repository root:  pipeline/.venv/bin/python pipeline/tests/test_tuning.py
"""

import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "pipeline")
from efs.evaluate import GRIDS, Config, run_fold  # noqa: E402

rng = np.random.default_rng(1)
n, p = 60, 120
y = np.r_[np.ones(36, int), np.zeros(24, int)]
X = rng.normal(8, 1, size=(p, n))
X[:5] += 0.9 * y                                    # 5 informative genes
batch = np.array(["a", "b"] * (n // 2))
X[:, batch == "b"] += 0.5                           # a batch effect for ComBat to remove
cols = [f"GSM{i}" for i in range(n)]
expr = pd.DataFrame(X, index=[f"g{i}" for i in range(p)], columns=cols)
sheet = pd.DataFrame({"label": y, "batch_year": batch}, index=cols)

test = np.r_[0:6, 36:42]                            # 6 cases + 6 controls
train = np.setdiff1d(np.arange(n), test)
cfg = Config(selectors=["wilcoxon", "variance"], n_bags=5, k_max=4, seed=3)

preds, _ = run_fold("f1", train, test, expr, sheet, cfg)
for clf, grid in GRIDS.items():
    chosen = preds.loc[preds["classifier"] == clf, "params"].map(json.loads)
    for key, values in grid.items():
        name = key.split("__")[-1]
        assert chosen.map(lambda d: d[name] in values).all(), f"{clf} {name} outside the grid"
print("params:", preds.groupby("classifier")["params"].agg(lambda s: s.value_counts().to_dict()).to_dict())

flipped = sheet.copy()
flipped.iloc[test, flipped.columns.get_loc("label")] = 1 - y[test]
preds2, _ = run_fold("f1", train, test, expr, flipped, cfg)
assert np.array_equal(preds["score"].to_numpy(), preds2["score"].to_numpy()), "test labels leaked"
assert (preds["params"] == preds2["params"]).all(), "test labels changed the tuning"
print("OK: grids respected; flipping all test labels leaves every score unchanged")
