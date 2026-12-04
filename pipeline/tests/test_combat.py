"""ComBat.fit on the full core must reproduce sva::ComBat (reference from sva_combat_reference.R).

Run from the repository root:  pipeline/.venv/bin/python pipeline/tests/test_combat.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "pipeline")
from efs.combat import ComBat  # noqa: E402

ref = pd.read_csv("pipeline/tests/sva_combat_reference.csv.gz", index_col=0)
expr = pd.read_csv("pipeline/output/gpl570_genes_maxmean.csv.gz", index_col=0).loc[ref.index]
sheet = pd.read_csv("pipeline/output/core_samples.csv", index_col=0).loc[expr.columns]

ours = ComBat().fit(expr, sheet["batch_year"], sheet[["label"]])
diff = (ours - ref[expr.columns]).abs().to_numpy()
print(f"max |ours - sva| = {diff.max():.2e}, mean = {diff.mean():.2e}")
assert diff.max() < 1e-3, "fit() does not match sva::ComBat"

# apply() on the training arrays themselves differs from fit() only through the label term.
cb = ComBat()
fitted = cb.fit(expr, sheet["batch_year"], sheet[["label"]])
applied = cb.apply(expr, sheet["batch_year"])
gap = (fitted - applied).abs().to_numpy()
print(f"fit vs apply on same arrays: max {gap.max():.3f}, mean {gap.mean():.4f}")
print("ok")
