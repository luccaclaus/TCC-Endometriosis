"""SHAP explanation of the final model.

Which model: the winning classifier of the main run, fitted ONCE on all training arrays with all
k panel genes -- the Stage-3 model of 08_final_panel.py before any per-platform refit. Explained
on those same training arrays. No external set, no second classifier (kept simple on purpose).

Inputs are rebuilt exactly as in 08: training arrays of the main run, ComBat with the label
protected, per-study z-scores, panel = pipeline/output/final/<run>/panel.csv (so 08 must run first).

What is explained: the classifier's decision score (SVM: signed distance to the hyperplane;
GBM: log-odds), not a probability. Background = the training arrays, interventional SHAP:
each gene's value is compared with its average over the training arrays, treating genes as
independent. Base value + sum of a sample's SHAP values = its score (checked below).
  - SVM (linear): exact, phi_ij = w_j * (x_ij - mean_j)  (shap.LinearExplainer)
  - GBM: exact for trees (shap.TreeExplainer, interventional)

SHAP describes what the MODEL uses, not biology or causation; correlated genes share credit
in a way that depends on the model.

Run from the repository root:  pipeline/.venv/bin/python pipeline/09_shap.py --run main
Outputs (pipeline/output/final/<run>/): shap_values.csv (arrays x genes), shap_importance.csv
  (genes by mean |SHAP|; `direction` = Spearman correlation between the gene's value and its
  SHAP value: + means higher expression pushes towards endometriosis), shap_beeswarm.png
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from efs.combat import ComBat  # noqa: E402
from efs.evaluate import decision, fit_tuned  # noqa: E402

OUT = Path("pipeline/output")


def _load(script: str):
    spec = importlib.util.spec_from_file_location(script.replace(".py", "").lstrip("0123456789_"),
                                                  Path(__file__).parent / script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="main CV run (08 must have been run on it)")
    ap.add_argument("--classifier", choices=["svm", "gbm"], help="override the winner's classifier")
    args = ap.parse_args()

    run = OUT / "runs" / args.run
    meta = json.loads((run / "config.json").read_text())
    a, cfg = meta["args"], meta["config"]
    clf = args.classifier or json.loads((run / "best.json").read_text())["winner"]["classifier"]
    dest = OUT / "final" / args.run
    panel = pd.read_csv(dest / "panel.csv").sort_values("rank")["gene"].tolist()

    # training data exactly as in 08
    sheet = pd.read_csv(OUT / "core_samples.csv", index_col=0, dtype={"batch_year": str})
    sheet = _load("04_run_cv.py").select_samples(sheet, a["controls"], a["gse6364_controls"])
    expr = pd.read_csv(OUT / f"gpl570_genes_{a['genes']}.csv.gz", index_col=0)[sheet.index]
    y = sheet["label"].to_numpy()
    if cfg["combat"] != "none":
        expr = ComBat().fit(expr, sheet[cfg["batch_col"]], sheet[["label"]])
    X = _load("08_final_panel.py").zscore(expr).loc[panel].T          # arrays x panel genes

    model, params = fit_tuned(clf, X.to_numpy(), y, cfg["seed"], 5)
    score = decision(model, X.to_numpy())

    if clf == "svm":
        scaler, svc = model.named_steps["standardscaler"], model.named_steps["svc"]
        Xs = scaler.transform(X.to_numpy())
        explainer = shap.LinearExplainer((svc.coef_.ravel(), svc.intercept_[0]),
                                         shap.maskers.Independent(Xs, max_samples=len(Xs)))
        ex = explainer(Xs)
    else:
        explainer = shap.TreeExplainer(model, data=shap.maskers.Independent(X.to_numpy(), max_samples=len(X)),
                                       feature_perturbation="interventional")
        ex = explainer(X.to_numpy())
    values = ex.values
    base = np.broadcast_to(ex.base_values, len(y))
    gap = np.abs(base + values.sum(axis=1) - score).max()
    assert gap < 1e-4, f"SHAP values don't add up to the decision score (max gap {gap:.2e})"

    sv = pd.DataFrame(values, index=X.index, columns=panel)
    sv.insert(0, "label", y)
    sv.to_csv(dest / "shap_values.csv")
    imp = pd.DataFrame({
        "gene": panel,
        "panel_rank": np.arange(1, len(panel) + 1),
        "mean_abs_shap": np.abs(values).mean(axis=0),
        "direction": [spearmanr(X[g], values[:, j]).statistic for j, g in enumerate(panel)],
    }).sort_values("mean_abs_shap", ascending=False)
    imp.insert(0, "shap_rank", np.arange(1, len(panel) + 1))
    imp.to_csv(dest / "shap_importance.csv", index=False)

    shap.plots.beeswarm(shap.Explanation(values, base_values=base, data=X.to_numpy(),
                                         feature_names=panel),
                        max_display=len(panel), show=False)
    plt.xlabel(f"SHAP value (impact on the {clf.upper()} decision score)")
    plt.tight_layout()
    plt.savefig(dest / "shap_beeswarm.png", dpi=200, bbox_inches="tight")

    print(f"{clf} fitted on {len(y)} training arrays x {len(panel)} panel genes; params {params}")
    print(f"additivity check: max |base + sum(SHAP) - score| = {gap:.1e}")
    print(imp.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
