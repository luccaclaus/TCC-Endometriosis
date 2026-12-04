"""Kuncheva (2007) consistency index, as written in tcc.tex §Feature Selection Stability.

I_C(A, B) = (r p - k^2) / (k (p - k)),  r = |A ∩ B|, |A| = |B| = k, p = number of features.
Stability of a method at size k = mean I_C over all pairs of its top-k subsets (one per fold).
"""

from __future__ import annotations

from itertools import combinations

import numpy as np


def kuncheva(a, b, p: int) -> float:
    a, b = set(a), set(b)
    k = len(a)
    if k != len(b):
        raise ValueError("Kuncheva's index needs subsets of equal size")
    if k in (0, p):
        return float("nan")                                   # undefined at the extremes
    r = len(a & b)
    return (r * p - k * k) / (k * (p - k))


def kuncheva_mean(subsets: list, p: int) -> float:
    vals = [kuncheva(a, b, p) for a, b in combinations(subsets, 2)]
    return float(np.mean(vals)) if vals else float("nan")
