"""ComBat (Johnson, Li & Rabinovic 2007), parametric empirical Bayes, split into fit and apply.

Why not just call sva::ComBat on everything: with the label as a protected covariate, ComBat
uses the labels of every array it sees. Run once on the whole core, the test folds' labels
shape the correction their own predictions are scored on, and in an unbalanced design it
inflates group differences (Nygaard, Rødland & Hovig 2016). Fitting on the training fold only
and applying the frozen parameters to the test fold keeps the test labels out.

fit():   the algorithm of sva::ComBat (par.prior = TRUE), on training arrays with their labels.
apply(): adjusts new arrays without labels. A new array's covariate part is unknown, so it is
         replaced by the training average (x-bar times beta). Location is then exact; the scale
         step shrinks the label effect of test arrays by 1/sqrt(delta), which is close to 1 when
         the batch variance is near the pooled one. Batches unseen in training (leave-one-batch-
         out) get their own gamma/delta estimated from the new arrays themselves, label-free.

`tests/test_combat.py` checks fit + apply on the same arrays against sva::ComBat output.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def _batch_design(batch: np.ndarray, levels: np.ndarray) -> np.ndarray:
    return (batch[:, None] == levels[None, :]).astype(float)


def _priors(gamma_hat: np.ndarray, delta_hat: np.ndarray):
    gamma_bar = gamma_hat.mean(axis=1)
    t2 = gamma_hat.var(axis=1, ddof=1)
    m = delta_hat.mean(axis=1)
    s2 = delta_hat.var(axis=1, ddof=1)
    a = (2 * s2 + m**2) / s2
    b = (m * s2 + m**3) / s2
    return gamma_bar, t2, a, b


def _it_sol(s: np.ndarray, g_hat, d_hat, g_bar, t2, a, b, conv=1e-4, max_iter=10_000):
    """Joint posterior of (gamma, delta) for one batch, iterated as in sva's it.sol."""
    n = s.shape[1]
    g_old, d_old = g_hat.copy(), d_hat.copy()
    for _ in range(max_iter):
        g_new = (n * t2 * g_hat + d_old * g_bar) / (n * t2 + d_old)
        sum2 = ((s - g_new[:, None]) ** 2).sum(axis=1)
        d_new = (0.5 * sum2 + b) / (n / 2.0 + a - 1.0)
        change = max(np.max(np.abs(g_new - g_old) / g_old), np.max(np.abs(d_new - d_old) / d_old))
        g_old, d_old = g_new, d_new
        if not np.isfinite(change):
            raise FloatingPointError("ComBat EB iteration produced NaN/inf (a gene with zero variance?)")
        if change <= conv:
            return g_new, d_new
    raise RuntimeError(f"ComBat EB iteration did not converge in {max_iter} steps")


def _eb(s_data: np.ndarray, batch: np.ndarray, levels: np.ndarray):
    """Empirical-Bayes gamma*/delta* per batch from standardized data (genes x arrays)."""
    sizes = {lv: int((batch == lv).sum()) for lv in levels}
    small = {lv: n for lv, n in sizes.items() if n < 2}
    if small:
        # a batch variance needs >= 2 arrays; sva::ComBat also refuses this without mean.only
        raise ValueError(f"ComBat needs at least 2 arrays per batch, got {small}")
    gamma_hat = np.stack([s_data[:, batch == lv].mean(axis=1) for lv in levels])
    delta_hat = np.stack([s_data[:, batch == lv].var(axis=1, ddof=1) for lv in levels])
    g_bar, t2, a, b = _priors(gamma_hat, delta_hat)
    gamma_star, delta_star = np.empty_like(gamma_hat), np.empty_like(delta_hat)
    for i, lv in enumerate(levels):
        gamma_star[i], delta_star[i] = _it_sol(
            s_data[:, batch == lv], gamma_hat[i], delta_hat[i], g_bar[i], t2[i], a[i], b[i]
        )
    return gamma_star, delta_star


@dataclass
class ComBat:
    """genes x arrays in, genes x arrays out (pandas, so gene/sample labels stay attached)."""

    levels: np.ndarray | None = None
    stand_mean_avg: np.ndarray | None = None   # grand mean + training-average covariate effect
    var_pooled: np.ndarray | None = None
    gamma_star: np.ndarray | None = None
    delta_star: np.ndarray | None = None

    def fit(self, data: pd.DataFrame, batch, covariates: pd.DataFrame | None = None) -> pd.DataFrame:
        y = data.to_numpy(float)
        batch = np.asarray(batch).astype(str)
        self.levels = np.unique(batch)
        n = y.shape[1]
        xb = _batch_design(batch, self.levels)
        cov = np.zeros((n, 0)) if covariates is None else covariates.to_numpy(float)
        design = np.hstack([xb, cov])
        if np.linalg.matrix_rank(design) < design.shape[1]:
            raise ValueError("covariates are confounded with batch (a batch has one class only?)")
        b_hat = np.linalg.solve(design.T @ design, design.T @ y.T)          # (B+c) x genes
        n_batch = xb.sum(axis=0)
        grand_mean = (n_batch / n) @ b_hat[: len(self.levels)]
        self.var_pooled = ((y - (design @ b_hat).T) ** 2).mean(axis=1)
        cov_effect = (cov @ b_hat[len(self.levels):]).T if cov.shape[1] else np.zeros_like(y)
        stand_mean = grand_mean[:, None] + cov_effect
        self.stand_mean_avg = grand_mean + cov_effect.mean(axis=1)

        sd = np.sqrt(self.var_pooled)[:, None]
        s_data = (y - stand_mean) / sd
        self.gamma_star, self.delta_star = _eb(s_data, batch, self.levels)
        return self._adjust(s_data, batch, self.gamma_star, self.delta_star, stand_mean, data)

    def apply(self, data: pd.DataFrame, batch) -> pd.DataFrame:
        """Adjust arrays with no labels, using the parameters frozen by fit()."""
        y = data.to_numpy(float)
        batch = np.asarray(batch).astype(str)
        stand_mean = np.repeat(self.stand_mean_avg[:, None], y.shape[1], axis=1)
        sd = np.sqrt(self.var_pooled)[:, None]
        s_data = (y - stand_mean) / sd
        levels = list(self.levels)
        gamma, delta = self.gamma_star, self.delta_star
        unseen = np.setdiff1d(np.unique(batch), self.levels)
        if unseen.size:
            g_new, d_new = _eb(s_data, batch, unseen)
            levels += list(unseen)
            gamma, delta = np.vstack([gamma, g_new]), np.vstack([delta, d_new])
        return self._adjust(s_data, batch, gamma, delta, stand_mean, data, np.array(levels))

    def _adjust(self, s_data, batch, gamma, delta, stand_mean, like, levels=None):
        levels = self.levels if levels is None else levels
        pos = {lv: i for i, lv in enumerate(levels)}
        idx = np.array([pos[b] for b in batch])
        adj = (s_data - gamma[idx].T) / np.sqrt(delta[idx].T)
        out = adj * np.sqrt(self.var_pooled)[:, None] + stand_mean
        return pd.DataFrame(out, index=like.index, columns=like.columns)
