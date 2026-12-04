"""Metrics and stability for one run of 04_run_cv.py.

Per fold: ROC-AUC, AUC-PR (average precision, secondary, never used to choose),
MCC, balanced accuracy, sensitivity, specificity. Then mean and SD across
folds, per selector x method x classifier x k. Stability per selector x method x k: mean
pairwise Kuncheva index of the top-k sets across folds (p = number of genes in the run).
A fold whose test set has one class only (possible in LOBO) gets no AUC/MCC.

Final k per selector x method x classifier: the one-standard-error rule (Hastie et al. 2009,
s7.10), fixed in advance -- the smallest k whose mean AUC is within one SE of the best mean AUC.
SE = SD of the per-fold AUCs / sqrt(K), K = folds of ONE repetition (5): the
SE of a single K-fold CV, as in ESL. Dividing by sqrt(all folds) would shrink the SE with every
extra repeat although the repeats reuse the same women, and with enough repeats the rule would
collapse into picking the maximum. This way repeats only smooth the mean curve. Remaining
optimism is not measured here (no nested CV); the external validation is free of it.

Best combination: among the 16 ensemble candidates (4 selectors x {borda, mean_score} x
{svm, gbm}; "single" is the baseline, never a candidate), the highest mean AUC at its 1-SE k;
every candidate within one SE of that leader is tied, and the tie goes to the higher Kuncheva at
its own k.

Ensemble vs single: for the winner only, the per-fold AUC of the
ensemble is compared with that of the same selector's single run (same classifier, same k) by the
corrected resampled t-test (Nadeau & Bengio 2003; for repeated k-fold CV: Bouckaert & Frank 2004):
t = mean(d) / sqrt((1/J + n_test/n_train) * var(d)), df = J - 1, two-sided. The plain paired
t-test would treat the J overlapping folds as independent and be far too liberal. The other
combinations are reported descriptively.

Writes metrics.csv, stability.csv, curves.png; for stratified runs also chosen_k.csv and best.json
(LOSO/LOBO have 1-2 folds: no SE, and they never choose). With --reference <main run>, also
at_reference_winner.csv: this run at the main winner's selector/classifier/k, ensemble and single.

Run from the repository root:  pipeline/.venv/bin/python pipeline/05_summarize.py <run name> [--reference main]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,  # noqa: E402
                             matthews_corrcoef, roc_auc_score)  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from efs.stability import kuncheva_mean  # noqa: E402

KEYS = ["selector", "method", "classifier", "k"]


def fold_metrics(g: pd.DataFrame) -> pd.Series:
    y, s, p = g["y_true"], g["score"], g["y_pred"]
    two = y.nunique() == 2
    return pd.Series({
        "auc": roc_auc_score(y, s) if two else np.nan,
        "aucpr": average_precision_score(y, s) if two else np.nan,
        "aucpr_chance": y.mean(),                 # AUC-PR of a random score = share of cases
        "mcc": matthews_corrcoef(y, p) if two else np.nan,
        "bacc": balanced_accuracy_score(y, p) if two else np.nan,
        "sens": ((p == 1) & (y == 1)).sum() / max((y == 1).sum(), 1),
        "spec": ((p == 0) & (y == 0)).sum() / max((y == 0).sum(), 1),
        "n_test": len(y),
    })


def one_se_k(g: pd.DataFrame, k_folds: int) -> pd.Series:
    """g: one selector x method x classifier, one row per k. k_folds = folds of one repetition."""
    g = g.sort_values("k")
    se = g["auc_std"] / np.sqrt(k_folds)
    best = g["auc_mean"].idxmax()
    threshold = g.at[best, "auc_mean"] - se[best]
    chosen = g.loc[g["auc_mean"] >= threshold, "k"].min()
    row = g[g["k"] == chosen].iloc[0]
    return pd.Series({
        "k_best": int(g.at[best, "k"]), "auc_best": g.at[best, "auc_mean"], "se_best": se[best],
        "k_1se": int(chosen), "auc_1se": row["auc_mean"], "se_1se": row["auc_std"] / np.sqrt(k_folds),
    })


def pick_best(chosen: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """Highest AUC at the 1-SE k among the ensemble candidates; within one SE of it -> Kuncheva."""
    cand = chosen[chosen["method"] != "single"].sort_values("auc_1se", ascending=False)
    leader = cand.iloc[0]
    tied = cand[cand["auc_1se"] >= leader["auc_1se"] - leader["se_1se"]]
    winner = tied.sort_values(["kuncheva_1se", "auc_1se"], ascending=False).iloc[0]
    return winner, tied


def corrected_ttest(d: np.ndarray, n_train: float, n_test: float) -> dict:
    """Nadeau & Bengio (2003) corrected resampled t-test on per-fold differences d."""
    from scipy import stats
    d = d[~np.isnan(d)]
    J = len(d)
    se = np.sqrt((1 / J + n_test / n_train) * d.var(ddof=1))
    t = d.mean() / se if se > 0 else np.nan
    p = 2 * stats.t.sf(abs(t), df=J - 1) if se > 0 else np.nan
    return {"mean_diff": float(d.mean()), "t": float(t), "df": J - 1, "p": float(p), "n_folds": J}


def choose(run: Path, meta: dict, summary: pd.DataFrame, per_fold: pd.DataFrame,
           stab: pd.DataFrame) -> pd.DataFrame:
    """1-SE k per combination, best of the 16, and the corrected t-test against single."""
    combo = ["selector", "method", "classifier"]
    a = meta["args"]
    k_folds = a["folds"]                       # folds of ONE repetition (see module docstring)
    chosen = summary.groupby(combo).apply(one_se_k, k_folds=k_folds, include_groups=False).reset_index()
    chosen = chosen.merge(stab.rename(columns={"k": "k_1se", "kuncheva": "kuncheva_1se"}),
                          on=["selector", "method", "k_1se"], how="left")
    chosen.to_csv(run / "chosen_k.csv", index=False)
    winner, tied = pick_best(chosen)
    # ensemble vs single for the winner: same selector, classifier and k; paired by fold
    sel_k = (per_fold["selector"] == winner["selector"]) & (per_fold["classifier"] == winner["classifier"]) \
        & (per_fold["k"] == winner["k_1se"])
    ens = per_fold[sel_k & (per_fold["method"] == winner["method"])].set_index("fold")["auc"]
    sng = per_fold[sel_k & (per_fold["method"] == "single")].set_index("fold")["auc"]
    n = meta["n_arrays"]
    n_test = n / k_folds
    vs_single = corrected_ttest((ens - sng.reindex(ens.index)).to_numpy(), n - n_test, n_test)
    (run / "best.json").write_text(json.dumps({
        "winner": {c: (v.item() if hasattr(v, "item") else v) for c, v in winner.items()},
        "tied_with_leader": tied[combo].astype(str).agg("/".join, axis=1).tolist(),
        "ensemble_vs_single": vs_single,
    }, indent=2))

    cols = combo + ["k_best", "auc_best", "k_1se", "auc_1se", "se_1se", "kuncheva_1se"]
    print(chosen[cols].sort_values("auc_1se", ascending=False).round(3).to_string(index=False))
    print(f"\nwinner: {'/'.join(str(winner[c]) for c in combo)}  k = {int(winner['k_1se'])}  "
          f"AUC = {winner['auc_1se']:.3f}  Kuncheva = {winner['kuncheva_1se']:.3f}  "
          f"({len(tied)} candidates within one SE of the leader)")
    w = summary[(summary[combo] == winner[combo]).all(axis=1) & (summary["k"] == winner["k_1se"])].iloc[0]
    print(f"winner AUC-PR = {w['aucpr_mean']:.3f} (SD {w['aucpr_std']:.3f}; "
          f"chance = {w['aucpr_chance_mean']:.3f})")
    print(f"ensemble vs single (corrected resampled t-test): diff = {vs_single['mean_diff']:+.3f}, "
          f"t = {vs_single['t']:.2f}, df = {vs_single['df']}, p = {vs_single['p']:.3f}")
    return chosen


def report_reference(run: Path, reference: str, summary: pd.DataFrame, stab: pd.DataFrame) -> None:
    """This run's metrics at the reference (main) run's winner: same selector, classifier and k,
    for the winning aggregation and for the single baseline. Writes at_reference_winner.csv."""
    w = json.loads((Path("pipeline/output/runs") / reference / "best.json").read_text())["winner"]
    k = int(w["k_1se"])
    rows = summary[(summary["selector"] == w["selector"]) & (summary["classifier"] == w["classifier"])
                   & (summary["k"] == k) & summary["method"].isin([w["method"], "single"])]
    rows = rows.merge(stab, on=["selector", "method", "k"], how="left")
    rows.insert(0, "reference", reference)
    rows.to_csv(run / "at_reference_winner.csv", index=False)
    print(f"\nat the winner of '{reference}' ({w['selector']}/{w['method']}/{w['classifier']}, k = {k}):")
    print(rows.drop(columns="reference").round(3).to_string(index=False))


def main(name: str, reference: str | None = None) -> None:
    run = Path("pipeline/output/runs") / name
    meta = json.loads((run / "config.json").read_text())
    preds = pd.read_csv(run / "predictions.csv.gz")
    ranks = pd.read_csv(run / "rankings.csv.gz")

    per_fold = preds.groupby(KEYS + ["fold"]).apply(fold_metrics, include_groups=False).reset_index()
    per_fold.to_csv(run / "metrics_per_fold.csv", index=False)
    summary = per_fold.groupby(KEYS)[["auc", "aucpr", "aucpr_chance", "mcc", "bacc", "sens", "spec"]].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary["n_folds"] = per_fold.groupby(KEYS)["auc"].count()      # folds with both classes
    summary = summary.reset_index()
    summary.to_csv(run / "metrics.csv", index=False)

    p = meta["n_genes"]
    rows = []
    for (sel, method), g in ranks.groupby(["selector", "method"]):
        for k in range(1, int(g["position"].max()) + 1):
            sets = [f.loc[f["position"] <= k, "gene"].tolist() for _, f in g.groupby("fold")]
            rows.append({"selector": sel, "method": method, "k": k, "kuncheva": kuncheva_mean(sets, p)})
    stab = pd.DataFrame(rows)
    stab.to_csv(run / "stability.csv", index=False)

    combo = ["selector", "method", "classifier"]
    a = meta["args"]
    chosen = None
    if a["cv"] == "stratified":
        chosen = choose(run, meta, summary, per_fold, stab)
    # LOSO (1 fold) and LOBO (2 folds) choose nothing: no SE from 1 fold, and they are never used
    # to pick the winner or k. They, and the stratified sensitivity runs, are read at the main
    # run's winner via --reference.
    if reference:
        report_reference(run, reference, summary, stab)
    sels = sorted(summary["selector"].unique())
    clfs = sorted(summary["classifier"].unique())
    fig, axes = plt.subplots(len(clfs) + 1, len(sels), figsize=(4 * len(sels), 3.2 * (len(clfs) + 1)),
                             squeeze=False, sharex=True)
    for j, sel in enumerate(sels):
        for i, clf in enumerate(clfs):
            ax = axes[i, j]
            for method, g in summary[(summary.selector == sel) & (summary.classifier == clf)].groupby("method"):
                line, = ax.plot(g["k"], g["auc_mean"], label=method)
                kc = pd.Series(dtype=int) if chosen is None else chosen.loc[(chosen.selector == sel) & (chosen.method == method)
                                & (chosen.classifier == clf), "k_1se"]
                if len(kc):
                    ax.axvline(int(kc.iloc[0]), color=line.get_color(), ls=":", lw=1)
            ax.set_title(f"{sel} / {clf}")
            ax.set_ylabel("ROC-AUC")
            ax.set_ylim(0.4, 1.0)
        ax = axes[-1, j]
        for method, g in stab[stab.selector == sel].groupby("method"):
            ax.plot(g["k"], g["kuncheva"], label=method)
        ax.set_ylabel("Kuncheva")
        ax.set_xlabel("k")
        ax.set_ylim(-0.05, 1.0)
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(run / "curves.png", dpi=120)



if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("name", help="run directory under pipeline/output/runs")
    ap.add_argument("--reference", help="also report this run at the winner of the given (main) run")
    args = ap.parse_args()
    main(args.name, args.reference)
