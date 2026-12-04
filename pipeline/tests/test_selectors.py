"""Selectors against independent references, plus timing on the real core.

Run from the repository root:  pipeline/.venv/bin/python pipeline/tests/test_selectors.py
"""

import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, norm

sys.path.insert(0, "pipeline")
from efs.selectors import _mdl_cuts, info_gain, symmetrical_uncertainty, variance, wilcoxon  # noqa: E402

rng = np.random.default_rng(0)

# Wilcoxon |z| must match scipy's two-sided asymptotic p-value (tie-corrected, no continuity).
X = np.round(rng.normal(size=(40, 30)), 1)                  # rounding forces ties
y = np.r_[np.ones(18), np.zeros(22)].astype(int)
z = wilcoxon(X, y)
p_ref = np.array([mannwhitneyu(X[y == 1, g], X[y == 0, g], method="asymptotic",
                               use_continuity=False).pvalue for g in range(X.shape[1])])
assert np.allclose(2 * norm.sf(z), p_ref), "wilcoxon z disagrees with scipy"

# MDL: a perfectly separable gene gets exactly one cut, between the classes.
sep = np.r_[rng.normal(5, 0.1, 30), rng.normal(0, 0.1, 30)]
lab = np.r_[np.ones(30), np.zeros(30)].astype(int)
cuts = _mdl_cuts(sep, lab)
assert len(cuts) == 1 and 0.3 < cuts[0] < 4.7, cuts

# IG of the separable gene = H(C) = 1 bit; SU = 1 too.
Xs = np.c_[sep, rng.normal(size=60)]
ig, su = info_gain(Xs, lab), symmetrical_uncertainty(Xs, lab)
assert np.isclose(ig[0], 1.0) and np.isclose(su[0], 1.0), (ig, su)
assert np.allclose(variance(Xs), Xs.var(axis=0, ddof=1))

# Timing on the real gene matrix.
expr = pd.read_csv("pipeline/output/gpl570_genes_maxmean.csv.gz", index_col=0)
sheet = pd.read_csv("pipeline/output/core_samples.csv", index_col=0).loc[expr.columns]
Xr, yr = expr.T.to_numpy(), sheet["label"].to_numpy()
for name, f in [("wilcoxon", wilcoxon), ("ig", info_gain), ("variance", variance)]:
    t = time.perf_counter()
    s = f(Xr, yr)
    print(f"{name:9s} {time.perf_counter() - t:6.2f}s  nonzero {np.count_nonzero(s)}/{len(s)}")
print("ok")
