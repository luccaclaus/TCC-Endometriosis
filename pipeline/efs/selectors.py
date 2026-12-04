"""The four base selectors: Wilcoxon, IG, SU, variance.

Every selector takes X (arrays x genes) and y (0/1) and returns one score per gene, higher =
more relevant. Rankings are derived from scores elsewhere, so ensemble.py can aggregate either
positions (Borda) or scores (mean of scores).

IG and SU need discrete features. Each gene is discretized with the supervised MDL method of
Fayyad & Irani (1993), the default of FSelectorRcpp, which Colombelli et al. (2022) used for SU.
A gene with no accepted cut point ends up in a single bin and scores 0 on both, which is common
and expected: MDL refuses splits that the sample size can't justify.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


# --- Wilcoxon rank-sum --------------------------------------------------------------------

def wilcoxon(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """|z| of the Mann-Whitney U statistic (normal approximation, tie-corrected)."""
    y = np.asarray(y).astype(bool)
    n1, n2 = y.sum(), (~y).sum()
    n = n1 + n2
    r = rankdata(X, axis=0)                                  # ranks within each gene
    u = r[y].sum(axis=0) - n1 * (n1 + 1) / 2
    # tie correction: sum over tie groups of (t^3 - t), per gene
    srt = np.sort(X, axis=0)
    tie_term = np.zeros(X.shape[1])
    run = np.ones(X.shape[1])
    for i in range(1, n):
        same = srt[i] == srt[i - 1]
        run = np.where(same, run + 1, run)
        ended = ~same
        tie_term += np.where(ended, run**3 - run, 0.0)
        run = np.where(ended, 1.0, run)
    tie_term += run**3 - run
    sigma = np.sqrt(n1 * n2 / 12.0 * ((n + 1) - tie_term / (n * (n - 1))))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(sigma > 0, (u - n1 * n2 / 2.0) / sigma, 0.0)
    return np.abs(z)


# --- variance (unsupervised) --------------------------------------------------------------

def variance(X: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
    """Never looks at y. Must run on log2 values *before* any per-gene scaling."""
    return X.var(axis=0, ddof=1)


# --- MDL discretization + IG / SU ---------------------------------------------------------

def _entropy(counts: np.ndarray) -> float:
    total = counts.sum()
    if total == 0:
        return 0.0
    p = counts[counts > 0] / total
    return float(-(p * np.log2(p)).sum())


def _mdl_cuts(values: np.ndarray, labels: np.ndarray) -> list[float]:
    """Fayyad-Irani recursive minimum-entropy partition with the MDL stopping rule (binary y)."""
    order = np.argsort(values, kind="stable")
    v, c = values[order], labels[order].astype(int)
    cuts: list[float] = []

    def split(lo: int, hi: int) -> None:                     # segment v[lo:hi]
        n = hi - lo
        if n < 2:
            return
        seg_v, seg_c = v[lo:hi], c[lo:hi]
        pos_cum = np.cumsum(seg_c)[:-1]                     # positives left of each boundary
        left_n = np.arange(1, n)
        valid = seg_v[1:] != seg_v[:-1]                      # cut only between distinct values
        if not valid.any():
            return
        tot_pos = seg_c.sum()
        counts_all = np.array([n - tot_pos, tot_pos])
        ent_s = _entropy(counts_all)
        if ent_s == 0:
            return
        lp, ln_ = pos_cum, left_n - pos_cum
        rp, rn = tot_pos - pos_cum, (n - left_n) - (tot_pos - pos_cum)

        def h(a, b):
            t = a + b
            with np.errstate(divide="ignore", invalid="ignore"):
                pa, pb = a / t, b / t
                return -(np.nan_to_num(pa * np.log2(pa)) + np.nan_to_num(pb * np.log2(pb)))

        e = (left_n * h(lp, ln_) + (n - left_n) * h(rp, rn)) / n
        e = np.where(valid, e, np.inf)
        j = int(np.argmin(e))
        gain = ent_s - e[j]
        k = 2
        k1 = int((lp[j] > 0) + (ln_[j] > 0))
        k2 = int((rp[j] > 0) + (rn[j] > 0))
        e1 = _entropy(np.array([ln_[j], lp[j]]))
        e2 = _entropy(np.array([rn[j], rp[j]]))
        delta = np.log2(3**k - 2) - (k * ent_s - k1 * e1 - k2 * e2)
        if gain <= (np.log2(n - 1) + delta) / n:
            return
        cuts.append((seg_v[j] + seg_v[j + 1]) / 2.0)
        split(lo, lo + j + 1)
        split(lo + j + 1, hi)

    split(0, len(v))
    return sorted(cuts)


def mdl_discretize(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Bin index per value, genes discretized independently (arrays x genes, int)."""
    out = np.zeros(X.shape, dtype=np.int32)
    for g in range(X.shape[1]):
        cuts = _mdl_cuts(X[:, g], y)
        if cuts:
            out[:, g] = np.searchsorted(cuts, X[:, g], side="right")
    return out


def _ig_su(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y).astype(int)
    bins = mdl_discretize(X, y)
    h_c = _entropy(np.bincount(y, minlength=2))
    ig = np.zeros(X.shape[1])
    su = np.zeros(X.shape[1])
    n = len(y)
    for g in np.flatnonzero(bins.max(axis=0) > 0):           # single-bin genes stay 0
        b = bins[:, g]
        nb = b.max() + 1
        joint = np.zeros((nb, 2))
        np.add.at(joint, (b, y), 1)
        h_f = _entropy(joint.sum(axis=1))
        h_cf = sum(joint[i].sum() / n * _entropy(joint[i]) for i in range(nb))
        ig[g] = h_c - h_cf
        su[g] = 2 * ig[g] / (h_c + h_f) if (h_c + h_f) > 0 else 0.0
    return ig, su


def info_gain(X, y):
    return _ig_su(X, y)[0]


def symmetrical_uncertainty(X, y):
    return _ig_su(X, y)[1]


SELECTORS = {
    "wilcoxon": wilcoxon,
    "ig": info_gain,
    "su": symmetrical_uncertainty,
    "variance": variance,
}


def ranks_from_scores(scores: np.ndarray) -> np.ndarray:
    """Position of each gene, 1 = best. Ties share the average position."""
    return rankdata(-scores, method="average")
