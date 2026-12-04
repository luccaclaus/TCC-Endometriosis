"""Figures for the Results chapter, built from the lab run (no re-analysis).

Reads   lab_results/2026-11-14/  (runs/<run>/*.csv, final/main/*.csv)
        pipeline/output + geo-extract/data  (only for fig. 7: panel-gene expression per study)
Writes  texto/figuras/results/<name>.pdf (for LaTeX) and .png (300 dpi, to send around)

Figures
  1  cv_auc_stability_vs_k     AUC (SVM, GBM) and Kuncheva index vs k, per selector; chosen k marked
  2  cv_stability_gain         Kuncheva(ensemble) - Kuncheva(single run) vs k, per selector
  3  cv_tradeoff               AUC vs stability at each combination's chosen k (1-SE rule)
  4  cv_designs                winning recipe (wilcoxon/mean_score/svm, k=3) under each CV design
  5  external_roc              ROC: CV out-of-fold (20 repetitions) + the three validation sets
  6  external_pr               PR curves, one panel per validation set, with chance level
  7  external_forest           AUC with 95% bootstrap CI per validation set and subset
  8  panel_expression          per-study z-scored expression of the 3 panel genes, cases vs controls
  9  shap_beeswarm             copied from final/main (made by 09_shap.py)

Run from the repository root:  pipeline/.venv/bin/python pipeline/10_figures.py
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve  # noqa: E402

LAB = Path("lab_results/2026-11-14")
RUNS = LAB / "runs"
FINAL = LAB / "final" / "main"
DEST = Path("texto/figuras/results")

# reference palette (dataviz skill, light mode), validated: 4 slots pass CVD/normal-vision checks;
# aqua/yellow are < 3:1 on white -> always paired with direct labels or a legend + line style
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"

SELECTORS = ["wilcoxon", "ig", "su", "variance"]
SEL_NAME = {"wilcoxon": "Wilcoxon", "ig": "Information gain", "su": "Symmetrical uncertainty",
            "variance": "Variance"}
SEL_TITLE = {"wilcoxon": "Wilcoxon", "ig": "Information\ngain", "su": "Symmetrical\nuncertainty",
             "variance": "Variance"}
SEL_COLOR = {"wilcoxon": BLUE, "ig": ORANGE, "su": AQUA, "variance": YELLOW}
METHODS = ["borda", "mean_score", "single"]
METH_NAME = {"borda": "Borda count", "mean_score": "Mean of scores", "single": "Single run"}
METH_STYLE = {"borda": dict(color=BLUE, ls="-"), "mean_score": dict(color=ORANGE, ls="-"),
              "single": dict(color=MUTED, ls="--")}
CLF_NAME = {"svm": "SVM", "gbm": "GBM"}
WIN = dict(selector="wilcoxon", method="mean_score", classifier="svm", k=3)

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlecolor": INK, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "lines.linewidth": 1.6, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "pdf.fonttype": 42,
})
WIDTH = 6.3  # inches, about \textwidth


def save(fig, name: str) -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    fig.savefig(DEST / f"{name}.pdf")
    fig.savefig(DEST / f"{name}.png", dpi=300)
    plt.close(fig)
    print("wrote", DEST / f"{name}.pdf")


def load_run(run: str):
    m = pd.read_csv(RUNS / run / "metrics.csv")
    s = pd.read_csv(RUNS / run / "stability.csv")
    ck = pd.read_csv(RUNS / run / "chosen_k.csv") if (RUNS / run / "chosen_k.csv").exists() else None
    return m, s, ck


# ---------------------------------------------------------------- 1. AUC and stability vs k
def fig_auc_stability(m, s, ck):
    fig, axes = plt.subplots(3, 4, figsize=(WIDTH, 5.6), sharex=True)
    for j, sel in enumerate(SELECTORS):
        for i, clf in enumerate(["svm", "gbm"]):
            ax = axes[i, j]
            for meth in METHODS:
                d = m[(m.selector == sel) & (m.method == meth) & (m.classifier == clf)].sort_values("k")
                ax.plot(d.k, d.auc_mean, **METH_STYLE[meth], label=METH_NAME[meth])
                row = ck[(ck.selector == sel) & (ck.method == meth) & (ck.classifier == clf)].iloc[0]
                ax.plot(row.k_1se, row.auc_1se, "o", ms=4.5, color=METH_STYLE[meth]["color"],
                        mec="white", mew=0.8, zorder=5)
            if (sel, clf) == (WIN["selector"], WIN["classifier"]):
                ax.annotate(f"winner\nk = {WIN['k']}", xy=(WIN["k"], 0.876), xytext=(15, 0.66),
                            fontsize=7.5, color=INK2,
                            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7))
            ax.set_ylim(0.45, 0.95)
            if j == 0:
                ax.set_ylabel(f"AUC-ROC ({CLF_NAME[clf]})")
            else:
                ax.tick_params(labelleft=False)
        ax = axes[2, j]
        for meth in METHODS:
            d = s[(s.selector == sel) & (s.method == meth)].sort_values("k")
            ax.plot(d.k, d.kuncheva, **METH_STYLE[meth])
        ax.axhline(0.5, color=MUTED, lw=0.7, ls=":")
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("panel size $k$")
        if j == 0:
            ax.set_ylabel("Kuncheva index")
            ax.text(50, 0.52, "0.5", ha="right", va="bottom", fontsize=7, color=MUTED)
        else:
            ax.tick_params(labelleft=False)
        axes[0, j].set_title(SEL_TITLE[sel])
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.align_ylabels(axes[:, 0])
    fig.tight_layout(h_pad=0.8, w_pad=0.6, rect=(0, 0.04, 1, 1))
    fig.legend(h, l, loc="lower center", ncol=3, handlelength=2.2, bbox_to_anchor=(0.5, 0))
    save(fig, "cv_auc_stability_vs_k")


# ---------------------------------------------------------------- 2. stability gain of the ensemble
def fig_stability_gain(s):
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.5), sharey=True)
    for ax, meth in zip(axes, ["mean_score", "borda"]):
        for sel in SELECTORS:
            e = s[(s.selector == sel) & (s.method == meth)].set_index("k").kuncheva
            b = s[(s.selector == sel) & (s.method == "single")].set_index("k").kuncheva
            gain = (e - b).sort_index()
            ax.plot(gain.index, gain.values, color=SEL_COLOR[sel], label=SEL_NAME[sel])
        ax.axhline(0, color=AXIS, lw=0.9)
        ax.set_title(f"{METH_NAME[meth]} minus single run")
        ax.set_xlabel("panel size $k$")
    axes[0].set_ylabel("difference in Kuncheva index")
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=1.0, rect=(0, 0.1, 1, 1))
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0))
    save(fig, "cv_stability_gain")


# ---------------------------------------------------------------- 3. trade-off at the chosen k
def fig_tradeoff(ck):
    marker = {"mean_score": "o", "borda": "s", "single": "^"}
    fig, ax = plt.subplots(figsize=(WIDTH * 0.62, 3.3))
    for _, r in ck.iterrows():
        filled = r.method != "single"
        ax.errorbar(r.kuncheva_1se, r.auc_1se, yerr=r.se_1se, fmt="none", ecolor=GRID, lw=0.8, zorder=1)
        ax.plot(r.kuncheva_1se, r.auc_1se, marker[r.method], ms=6.5,
                mfc=SEL_COLOR[r.selector] if filled else "white", mec=SEL_COLOR[r.selector],
                mew=1.2 if not filled else 0.8, zorder=3)
    w = ck[(ck.selector == "wilcoxon") & (ck.method == "mean_score") & (ck.classifier == "svm")].iloc[0]
    ax.annotate("winner (Wilcoxon, mean of scores,\nSVM, k = 3)", xy=(w.kuncheva_1se, w.auc_1se),
                xytext=(0.52, 0.905), fontsize=7.5, color=INK2,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7))
    ax.text(0.94, 0.775, "Variance\n(stable, weaker)", ha="center", fontsize=7.5, color=INK2)
    ax.set_xlabel("Kuncheva index at the chosen $k$")
    ax.set_ylabel("AUC-ROC at the chosen $k$")
    ax.set_xlim(0.1, 1.02)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", mfc=SEL_COLOR[x], mec=SEL_COLOR[x], label=SEL_NAME[x])
         for x in SELECTORS]
    h += [Line2D([], [], marker=marker[x], ls="", mfc="white" if x == "single" else INK2,
                 mec=INK2, label=METH_NAME[x]) for x in ["mean_score", "borda", "single"]]
    ax.legend(handles=h, loc="center left", bbox_to_anchor=(1.0, 0.5), handletextpad=0.3)
    save(fig, "cv_tradeoff")


# ---------------------------------------------------------------- 4. CV designs
def fig_designs():
    rows = []
    m = pd.read_csv(RUNS / "main" / "metrics.csv")
    w = m[(m.selector == "wilcoxon") & (m.method == "mean_score") & (m.classifier == "svm") & (m.k == 3)].iloc[0]
    rows.append(("Main: stratified 5-fold ×20\n(79 cases / 43 controls)", w.auc_mean, w.auc_std, 100))
    labels = {"no2009": "Without the 2009 run\n(33 / 43)",
              "ctrl71": "All 71 controls\n(79 / 80)",
              "lobo": "Leave-one-batch-out\n(2004–05 and 2011 runs)",
              "loso": "Leave-one-study-out\n(GSE6364 only: 2 / 9)"}
    own = {}
    for run, lab in labels.items():
        a = pd.read_csv(RUNS / run / "at_reference_winner.csv")
        a = a[a.method == "mean_score"].iloc[0]
        rows.append((lab, a.auc_mean, a.auc_std, int(a.n_folds)))
        if (RUNS / run / "best.json").exists():
            b = json.loads((RUNS / run / "best.json").read_text())["winner"]
            own[lab] = b["auc_1se"]
    fig, ax = plt.subplots(figsize=(WIDTH * 0.8, 2.7))
    ys = np.arange(len(rows))[::-1]
    for y, (lab, mu, sd, n) in zip(ys, rows):
        if n > 1:
            ax.errorbar(mu, y, xerr=sd, fmt="o", color=BLUE, ms=6, capsize=0, lw=1.4, mec="white", mew=0.8)
        else:
            ax.plot(mu, y, "o", color=BLUE, ms=6, mec="white", mew=0.8)
        ax.text(1.02, y, f"{mu:.2f}  ({n} fold{'s' if n > 1 else ''})", va="center", ha="left",
                fontsize=7.5, color=INK2, transform=ax.get_yaxis_transform())
        if lab in own:
            ax.plot(own[lab], y, "D", ms=5, mfc="none", mec=ORANGE, mew=1.3, zorder=4)
    ax.axvline(0.5, color=MUTED, lw=0.8, ls=":")
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.set_xlim(0.2, 1.0)
    ax.set_xticks(np.arange(0.2, 1.01, 0.1))
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("AUC-ROC (mean ± SD over outer folds)")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=BLUE, label="winning recipe of the main run (k = 3)"),
                       Line2D([], [], marker="D", ls="", mfc="white", mec=ORANGE,
                              label="this design's own winner (1-SE rule)")],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1)
    save(fig, "cv_designs")


# ---------------------------------------------------------------- 5-7. external validation
STUDY_COLOR = {"GSE141549": ORANGE, "GSE120103": AQUA, "GSE25628": YELLOW}
STUDY_NOTE = {"GSE141549": "GSE141549 (Illumina, 63/37)", "GSE120103": "GSE120103 (Agilent, 14/18)",
              "GSE25628": "GSE25628 (GPL571, 8/6; PLD2 only)"}


def cv_oof() -> pd.DataFrame:
    p = pd.read_csv(RUNS / "main" / "predictions.csv.gz",
                    usecols=["fold", "selector", "method", "k", "classifier", "gsm", "y_true", "score"])
    p = p[(p.selector == WIN["selector"]) & (p.method == WIN["method"]) & (p.k == WIN["k"])
          & (p.classifier == WIN["classifier"])].copy()
    p["rep"] = p.fold.str.extract(r"r(\d+)f")[0].astype(int)
    return p


def fig_roc(oof, ext):
    fig, ax = plt.subplots(figsize=(WIDTH * 0.55, WIDTH * 0.55))
    aucs = [roc_auc_score(d.y_true, d.score) for _, d in oof.groupby("rep")]
    for i, (_, d) in enumerate(oof.groupby("rep")):
        fpr, tpr, _ = roc_curve(d.y_true, d.score)
        ax.plot(fpr, tpr, color=BLUE, lw=0.6, alpha=0.35,
                label=f"CV, out-of-fold (20 repetitions; mean AUC-ROC {np.mean(aucs):.2f})" if i == 0 else None)
    for st in ["GSE141549", "GSE120103", "GSE25628"]:
        d = ext[ext.study == st]
        fpr, tpr, _ = roc_curve(d.y_true, d.score)
        ax.plot(fpr, tpr, color=STUDY_COLOR[st], lw=1.8, drawstyle="steps-post",
                label=f"{STUDY_NOTE[st]}; AUC-ROC {roc_auc_score(d.y_true, d.score):.2f}")
    ax.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls=":")
    ax.set_xlabel("1 − specificity")
    ax.set_ylabel("sensitivity")
    ax.set_aspect("equal")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.17), fontsize=7.5)
    # the legend states the pooled CV AUC; per-repetition pooling gives a slightly different number
    # from the per-fold mean (0.876) -- report the latter in the text
    save(fig, "external_roc")
    return float(np.mean(aucs))


def fig_pr(ext, metrics):
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.4), sharey=True)
    for ax, st in zip(axes, ["GSE141549", "GSE120103", "GSE25628"]):
        d = ext[ext.study == st]
        prec, rec, _ = precision_recall_curve(d.y_true, d.score)
        ax.plot(rec, prec, color=STUDY_COLOR[st], lw=1.8, drawstyle="steps-post")
        r = metrics[(metrics.study == st) & (metrics.subset == "all")].iloc[0]
        ax.axhline(r.aucpr_chance, color=MUTED, lw=0.8, ls=":")
        ax.text(0.98, r.aucpr_chance + 0.02, f"chance {r.aucpr_chance:.2f}", va="bottom", ha="right",
                fontsize=7, color=MUTED)
        ax.set_title(f"{st}\nAUC-PR {r.aucpr:.2f}")
        ax.set_xlabel("recall")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.03)
    axes[0].set_ylabel("precision")
    fig.tight_layout(w_pad=0.8)
    save(fig, "external_pr")


def fig_forest(metrics):
    sub_name = {"all": "all samples", "no_medication": "without hormonal medication",
                "fertile": "fertile women", "infertile": "infertile women",
                "scan_2015-05-06": "scanned 6 May 2015"}
    w = json.loads((RUNS / "main" / "best.json").read_text())["winner"]   # read, not hardcoded
    mu, se = w["auc_1se"], w["se_1se"]
    rows = [("CV (main run)", None, mu, mu - 1.96 * se, mu + 1.96 * se, BLUE, "")]
    for _, r in metrics.iterrows():
        lab = f"{r.study}: {sub_name[r.subset]}" if r.subset == "all" else f"     {sub_name[r.subset]}"
        rows.append((lab, r.study, r.auc, r.auc_ci_low, r.auc_ci_high, STUDY_COLOR[r.study],
                     f"{int(r.n_cases)}/{int(r.n_controls)}"))
    fig, ax = plt.subplots(figsize=(WIDTH * 0.85, 3.2))
    ys = np.arange(len(rows))[::-1]
    for y, (lab, st, auc, lo, hi, col, n) in zip(ys, rows):
        ax.plot([lo, hi], [y, y], color=col, lw=1.6, solid_capstyle="round")
        ax.plot(auc, y, "o", color=col, ms=6, mec="white", mew=0.8, zorder=3)
        ax.text(1.03, y, f"{auc:.2f}", va="center", fontsize=7.5, color=INK2)
        if n:
            ax.text(1.18, y, n, va="center", fontsize=7.5, color=INK2)
    ax.text(1.03, ys[0] + 0.9, "AUC-ROC", fontsize=7.5, color=INK2, weight="bold")
    ax.text(1.18, ys[0] + 0.9, "cases/controls", fontsize=7.5, color=INK2, weight="bold")
    ax.axvline(0.5, color=MUTED, lw=0.8, ls=":")
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.set_xlim(0, 1.0)
    ax.set_ylim(-0.6, len(rows) - 0.1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("AUC-ROC with 95% CI (CV: mean ± 1.96 SE; validation: stratified bootstrap)")
    save(fig, "external_forest")


def _load(script: str):
    spec = importlib.util.spec_from_file_location("m" + script[:2], Path("pipeline") / script)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, "pipeline")
    spec.loader.exec_module(mod)
    return mod


def fig_panel_expression(panel_csv):
    """Same steps as 08_final_panel.py: training = global ComBat (label protected), then z-score per study."""
    fp = _load("08_final_panel.py")
    from efs.combat import ComBat
    cfg = json.loads((RUNS / "main" / "config.json").read_text())
    a, c = cfg["args"], cfg["config"]
    sheet = pd.read_csv("pipeline/output/core_samples.csv", index_col=0, dtype={"batch_year": str})
    sheet = _load("04_run_cv.py").select_samples(sheet, a["controls"], a["gse6364_controls"])
    expr = pd.read_csv(f"pipeline/output/gpl570_genes_{a['genes']}.csv.gz", index_col=0)[sheet.index]
    expr = ComBat().fit(expr, sheet[c["batch_col"]], sheet[["label"]])
    genes = list(panel_csv.gene)
    studies = {"Training (GPL570)": (expr, sheet["label"].to_numpy()),
               "GSE141549": None, "GSE120103": None, "GSE25628": None}
    for st, loader in [("GSE141549", fp.load_gse141549), ("GSE120103", fp.load_gse120103),
                       ("GSE25628", fp.load_gse25628)]:
        e, sh = loader(a["genes"])
        studies[st] = (e, sh["label"].to_numpy())

    fig, axes = plt.subplots(len(genes), 4, figsize=(WIDTH, 1.75 * len(genes) + 0.5), sharey=True)
    rng = np.random.default_rng(0)
    for j, (st, (e, lab)) in enumerate(studies.items()):
        z = fp.zscore(e.reindex(genes).dropna(how="all"))
        for i, g in enumerate(genes):
            ax = axes[i, j]
            ax.set_xticks([0, 1], ["control", "case"] if i == len(genes) - 1 else ["", ""])
            ax.set_xlim(-0.6, 1.6)
            ax.grid(axis="x", visible=False)
            if j == 0:
                ax.set_ylabel(f"{g}\nz-score", fontsize=8.5)
            if i == 0:
                ax.set_title(st)
            if g not in z.index:
                ax.text(0.5, 0.5, "not measured", ha="center", va="center", transform=ax.transAxes,
                        fontsize=7.5, color=MUTED)
                continue
            for x, cls, col in [(0, 0, MUTED), (1, 1, ORANGE)]:
                v = z.loc[g, lab == cls].to_numpy()
                ax.scatter(x + rng.uniform(-0.18, 0.18, v.size), v, s=7, color=col, alpha=0.55, lw=0)
                ax.plot([x - 0.3, x + 0.3], [v.mean()] * 2, color=INK, lw=1.6)
            d = z.loc[g, lab == 1].mean() - z.loc[g, lab == 0].mean()
            col_d = "d_training" if j == 0 else f"d_{st}"
            assert abs(d - panel_csv.set_index("gene").loc[g, col_d]) < 1e-6, (g, st, d)
            ax.text(0.97, 0.96, f"d = {d:+.2f}", ha="right", va="top", transform=ax.transAxes,
                    fontsize=7.5, color=INK2)
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    save(fig, "panel_expression")


def main() -> None:
    m, s, ck = load_run("main")
    fig_auc_stability(m, s, ck)
    fig_stability_gain(s)
    fig_tradeoff(ck)
    fig_designs()
    ext = pd.read_csv(FINAL / "predictions.csv")
    metrics = pd.read_csv(FINAL / "metrics.csv")
    pooled = fig_roc(cv_oof(), ext)
    print(f"CV pooled-per-repetition AUC (legend of external_roc): {pooled:.3f}")
    fig_pr(ext, metrics)
    fig_forest(metrics)
    fig_panel_expression(pd.read_csv(FINAL / "panel.csv"))
    shutil.copy(FINAL / "shap_beeswarm.png", DEST / "shap_beeswarm.png")
    print("copied shap_beeswarm.png")


if __name__ == "__main__":
    main()
