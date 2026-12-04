"""One outer fold of the experiment: batch correction, EFS, classifiers over k = 1..k_max.

Everything that looks at labels happens inside the fold, on training arrays only:
ComBat's fit (label protected), every selector, every bag, scaling and model training. The test
arrays are only transformed with frozen parameters and predicted.
"""

from __future__ import annotations

import json
import zlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .combat import ComBat
from .ensemble import hom_efs


@dataclass
class Config:
    selectors: list[str] = field(default_factory=lambda: ["wilcoxon", "ig", "su", "variance"])
    classifiers: list[str] = field(default_factory=lambda: ["svm", "gbm"])
    n_bags: int = 100                 # bag pilot plateau (pilot_bags.py)
    k_max: int = 50
    combat: str = "foldwise"          # foldwise | global | none
    batch_col: str = "batch_year"
    seed: int = 0
    inner_folds: int = 5              # 0 = no tuning, fixed defaults (fast debug runs only)


# Hyperparameter grids: the same budget of
# 4 candidates each. Values are listed simplest first; GridSearchCV keeps the first of tied
# candidates, so ties go to the simplest model (small C, stumps, fewer trees).
GRIDS = {
    "svm": {"svc__C": [0.01, 0.1, 1.0, 10.0]},
    "gbm": {"max_depth": [1, 3], "n_estimators": [100, 300]},
}


def make_classifier(name: str, seed: int):
    if name == "svm":
        # Linear kernel. Scaling is fitted on the training fold's top-k genes
        # only, after selection, so variance never sees scaled data. Balanced class weights for
        # the 79/43 imbalance.
        return make_pipeline(StandardScaler(), SVC(kernel="linear", C=1.0, class_weight="balanced"))
    if name == "gbm":
        # No class weighting: AUC (primary) is threshold-free and insensitive to class proportions.
        return GradientBoostingClassifier(learning_rate=0.1, random_state=seed)
    raise ValueError(name)


def fit_tuned(name: str, X: np.ndarray, y: np.ndarray, seed: int, inner_folds: int):
    """Inner CV on the outer training fold only (Varma & Simon 2006): pick the grid point with the
    best mean AUC, refit it on all of X. Returns (fitted model, chosen params)."""
    model = make_classifier(name, seed)
    if inner_folds == 0:
        return model.fit(X, y), {}
    inner = StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=seed)
    search = GridSearchCV(model, GRIDS[name], scoring="roc_auc", cv=inner, refit=True, n_jobs=1)
    search.fit(X, y)
    return search.best_estimator_, search.best_params_


def decision(model, X: np.ndarray) -> np.ndarray:
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return model.predict_proba(X)[:, 1]


def run_fold(fold: str, train: np.ndarray, test: np.ndarray, expr: pd.DataFrame,
             sheet: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """expr is genes x arrays, columns aligned with sheet. Returns (predictions, rankings)."""
    rng = np.random.default_rng([cfg.seed, zlib.crc32(fold.encode())])   # str hash() is salted
    y = sheet["label"].to_numpy()
    tr_cols, te_cols = expr.columns[train], expr.columns[test]

    if cfg.combat == "foldwise":
        cb = ComBat()
        tr = cb.fit(expr[tr_cols], sheet.loc[tr_cols, cfg.batch_col], sheet.loc[tr_cols, ["label"]])
        te = cb.apply(expr[te_cols], sheet.loc[te_cols, cfg.batch_col])
    else:                              # "global" is applied once, before the CV; "none" skips it
        tr, te = expr[tr_cols], expr[te_cols]

    Xtr, Xte = tr.T.to_numpy(), te.T.to_numpy()
    ytr, yte = y[train], y[test]
    genes = expr.index.to_numpy()

    orders = hom_efs(Xtr, ytr, cfg.selectors, cfg.n_bags, rng)

    preds, ranks = [], []
    for sel, by_method in orders.items():
        for method, order in by_method.items():
            top = order[: cfg.k_max]
            ranks.append(pd.DataFrame({"fold": fold, "selector": sel, "method": method,
                                       "position": np.arange(1, len(top) + 1), "gene": genes[top]}))
            for k in range(1, cfg.k_max + 1):
                cols = top[:k]
                for clf in cfg.classifiers:
                    model, params = fit_tuned(clf, Xtr[:, cols], ytr, cfg.seed, cfg.inner_folds)
                    preds.append(pd.DataFrame({
                        "fold": fold, "selector": sel, "method": method, "k": k, "classifier": clf,
                        "gsm": te_cols, "y_true": yte, "score": decision(model, Xte[:, cols]),
                        "y_pred": model.predict(Xte[:, cols]),   # thresholds: SVM 0, GBM 0.5
                        "params": json.dumps({p.split("__")[-1]: v for p, v in params.items()}),
                    }))
    return pd.concat(preds, ignore_index=True), pd.concat(ranks, ignore_index=True)
