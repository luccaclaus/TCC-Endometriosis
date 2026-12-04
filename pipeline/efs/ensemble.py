"""Homogeneous EFS: one selector, B bootstrap bags, one aggregated ranking.

For each bag the selector scores every gene. Two aggregations are derived from the same bags:
- borda: mean position across bags (same ordering as Borda count);
- mean_score: mean of the raw scores (valid because all bags use one selector, one scale).
The single-selector baseline is the same selector run once on the whole training fold.
"""

from __future__ import annotations

import numpy as np

from .selectors import SELECTORS, _ig_su, ranks_from_scores


def score_all(X: np.ndarray, y: np.ndarray, selectors: list[str]) -> dict[str, np.ndarray]:
    """Scores per selector; IG and SU share one MDL discretization when both are asked for."""
    out = {}
    if "ig" in selectors or "su" in selectors:
        ig, su = _ig_su(X, y)
        out.update({"ig": ig, "su": su})
    for name in selectors:
        if name not in out:
            out[name] = SELECTORS[name](X, y)
    return {k: out[k] for k in selectors}


def order_from(values: np.ndarray, ascending: bool) -> np.ndarray:
    """Gene indices best-first. Ties keep gene order (stable sort), so the result is reproducible."""
    key = values if ascending else -values
    return np.argsort(key, kind="stable")


def hom_efs(X: np.ndarray, y: np.ndarray, selectors: list[str], n_bags: int,
            rng: np.random.Generator) -> dict[str, dict[str, np.ndarray]]:
    """Returns {selector: {"borda": order, "mean_score": order, "single": order}}.

    Bags are drawn once and shared by all selectors, so selectors differ only by the selector.
    Bootstrap is stratified by class, so every bag keeps the training fold's class balance
    (an unstratified bag can be badly unbalanced at n ~ 130).
    """
    idx_pos, idx_neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    pos_sum = {s: np.zeros(X.shape[1]) for s in selectors}
    score_sum = {s: np.zeros(X.shape[1]) for s in selectors}
    for _ in range(n_bags):
        bag = np.r_[rng.choice(idx_pos, idx_pos.size), rng.choice(idx_neg, idx_neg.size)]
        for name, scores in score_all(X[bag], y[bag], selectors).items():
            pos_sum[name] += ranks_from_scores(scores)
            score_sum[name] += scores
    single = score_all(X, y, selectors)
    return {
        name: {
            "borda": order_from(pos_sum[name] / n_bags, ascending=True),
            "mean_score": order_from(score_sum[name] / n_bags, ascending=False),
            "single": order_from(single[name], ascending=False),
        }
        for name in selectors
    }
