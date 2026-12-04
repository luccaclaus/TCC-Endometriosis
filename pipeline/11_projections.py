"""t-SNE and UMAP projections of the training and external-validation sets on the final panel genes
(how much do the classes overlap in each dataset?).

Data preparation is exactly the one used for the panel-expression figure (10_figures.py, fig 8) and for
08_final_panel.py: training = global ComBat with the label protected, then every study z-scored per gene
across its own arrays. Only the panel genes enter the projection.

Outputs (texto/figuras/results/, .pdf + .png):
  projections_per_dataset  rows = datasets, columns = t-SNE / UMAP; each dataset embedded on its own
  projections_joint        all datasets embedded together (genes common to all) -> shows whether the
                           cases of one study sit where the controls of another sit (direction flip)
and pipeline/output/projections_overlap.csv: class overlap measured in the panel z-space itself
(not in the embedding, which distorts distances).

Overlap measure: for each array, the share of its 5 nearest neighbours (Euclidean, panel z-space) with
the same class, averaged over arrays; chance = the same average when neighbours are drawn at random
((n_c - 1)/(n - 1) per array). Near chance = classes fully overlap. It is label-direction-blind: a set
with reversed genes (AUC 0.35) can be as separated as one with AUC 0.65.

Run from the repository root: pipeline/.venv/bin/python pipeline/11_projections.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
import umap

sys.path.insert(0, "pipeline")
_spec = importlib.util.spec_from_file_location("figs", "pipeline/10_figures.py")
F = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F)          # palette, rcParams, save(), loaders (no figures are drawn)
plt = F.plt

SEED = 0
K_NN = 5
OUT_CSV = Path("pipeline/output/projections_overlap.csv")


def load_studies(genes: list[str]) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """{study: (z-scored panel expression, arrays x genes; sample sheet with 'label')}."""
    import json
    fp = F._load("08_final_panel.py")
    from efs.combat import ComBat
    cfg = json.loads((F.RUNS / "main" / "config.json").read_text())
    a, c = cfg["args"], cfg["config"]
    sheet = pd.read_csv("pipeline/output/core_samples.csv", index_col=0, dtype={"batch_year": str})
    sheet = F._load("04_run_cv.py").select_samples(sheet, a["controls"], a["gse6364_controls"])
    expr = pd.read_csv(f"pipeline/output/gpl570_genes_{a['genes']}.csv.gz", index_col=0)[sheet.index]
    expr = ComBat().fit(expr, sheet[c["batch_col"]], sheet[["label"]])
    out = {"Training (GPL570)": (expr, sheet)}
    for st, loader in [("GSE141549", fp.load_gse141549), ("GSE120103", fp.load_gse120103),
                       ("GSE25628", fp.load_gse25628)]:
        out[st] = loader(a["genes"])
    res = {}
    for st, (e, sh) in out.items():
        z = fp.zscore(e.reindex(genes).dropna(how="all"))
        res[st] = (z.T.loc[sh.index], sh)
    return res


def knn_overlap(X: np.ndarray, y: np.ndarray, k: int = K_NN) -> tuple[float, float]:
    """(mean same-class share among the k nearest neighbours, chance level for these class sizes)."""
    nn = NearestNeighbors(n_neighbors=k + 1).fit(X)
    idx = nn.kneighbors(X, return_distance=False)[:, 1:]      # drop the array itself
    same = (y[idx] == y[:, None]).mean()
    n = y.size
    chance = np.mean([(np.sum(y == yi) - 1) / (n - 1) for yi in y])
    return float(same), float(chance)


def embed(X: np.ndarray, method: str) -> np.ndarray:
    n = X.shape[0]
    if method == "t-SNE":
        perp = min(30.0, (n - 1) / 3)
        return TSNE(n_components=2, perplexity=perp, init="pca", random_state=SEED).fit_transform(X)
    return umap.UMAP(n_neighbors=min(15, n - 1), min_dist=0.3, random_state=SEED).fit_transform(X)


CLASS_STYLE = {0: dict(color=F.MUTED, label="control"), 1: dict(color=F.ORANGE, label="case")}


def scatter_classes(ax, E, y, markers=None):
    """markers: optional array of matplotlib marker codes per array."""
    m = markers if markers is not None else np.full(y.size, "o")
    for cls in (0, 1):
        for mk in np.unique(m):
            sel = (y == cls) & (m == mk)
            ax.scatter(E[sel, 0], E[sel, 1], s=14, marker=mk, color=CLASS_STYLE[cls]["color"],
                       alpha=0.75, lw=0.3, edgecolor="white")
    ax.set_xticks([]); ax.set_yticks([])
    ax.grid(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_visible(False)


def main() -> None:
    panel = pd.read_csv(F.FINAL / "panel.csv")
    genes = list(panel.gene)
    metrics = pd.read_csv(F.FINAL / "metrics.csv").query("subset == 'all'").set_index("study")
    studies = load_studies(genes)

    # ---------------------------------------------------------------- overlap table
    rows = []
    for st, (Z, sh) in studies.items():
        y = sh["label"].to_numpy().astype(int)
        same, chance = knn_overlap(Z.to_numpy(), y)
        rows.append(dict(study=st, n_genes=Z.shape[1], genes=" ".join(Z.columns), n_cases=int(y.sum()),
                         n_controls=int((y == 0).sum()), knn_same_class=same, knn_chance=chance,
                         auc=metrics.auc.get(st, np.nan)))
        if st == "GSE120103":
            for fert in ("fertile", "infertile"):
                keep = (sh["fertility"] == fert).to_numpy()
                s2, c2 = knn_overlap(Z.to_numpy()[keep], y[keep], k=min(K_NN, keep.sum() - 2))
                rows.append(dict(study=f"GSE120103 ({fert})", n_genes=Z.shape[1], genes=" ".join(Z.columns),
                                 n_cases=int(y[keep].sum()), n_controls=int((y[keep] == 0).sum()),
                                 knn_same_class=s2, knn_chance=c2, auc=np.nan))
    ov = pd.DataFrame(rows)
    sub = pd.read_csv(F.FINAL / "metrics.csv").set_index(["study", "subset"]).auc
    ov.loc[ov.study == "GSE120103 (fertile)", "auc"] = sub[("GSE120103", "fertile")]
    ov.loc[ov.study == "GSE120103 (infertile)", "auc"] = sub[("GSE120103", "infertile")]
    ov["excess_over_chance"] = ov.knn_same_class - ov.knn_chance
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    ov.to_csv(OUT_CSV, index=False)
    print(ov.drop(columns="genes").to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("wrote", OUT_CSV)

    # ---------------------------------------------------------------- per-dataset figure
    multi = [st for st, (Z, _) in studies.items() if Z.shape[1] >= 2]   # GSE25628 has PLD2 only
    fig, axes = plt.subplots(len(multi), 2, figsize=(F.WIDTH * 0.72, 2.35 * len(multi)))
    ovi = ov.set_index("study")
    for i, st in enumerate(multi):
        Z, sh = studies[st]
        y = sh["label"].to_numpy().astype(int)
        mk = None
        if st == "GSE120103":
            mk = np.where(sh["fertility"].to_numpy() == "fertile", "o", "^")
        for j, method in enumerate(("t-SNE", "UMAP")):
            ax = axes[i, j]
            scatter_classes(ax, embed(Z.to_numpy(), method), y, mk)
            if i == 0:
                ax.set_title(method)
            if j == 0:
                r = ovi.loc[st]
                auc = "" if np.isnan(r.auc) else f"AUC-ROC {r.auc:.2f}\n"
                ax.set_ylabel(f"{st}\n{int(r.n_cases)} cases / {int(r.n_controls)} ctrl\n{auc}"
                              f"5-NN same class {r.knn_same_class:.2f}\n(chance {r.knn_chance:.2f})",
                              fontsize=7.5, rotation=0, ha="right", va="center", labelpad=4)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", color=CLASS_STYLE[c]["color"], label=CLASS_STYLE[c]["label"])
               for c in (0, 1)]
    handles.append(Line2D([], [], marker="^", ls="", color=F.INK2, label="GSE120103 infertile"))
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.55, -0.02))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    F.save(fig, "projections_per_dataset")

    # ---------------------------------------------------------------- joint figure
    common = [g for g in genes if all(g in Z.columns for st, (Z, _) in studies.items() if st in multi)]
    Xs, ys, ds = [], [], []
    for st in multi:
        Z, sh = studies[st]
        Xs.append(Z[common].to_numpy()); ys.append(sh["label"].to_numpy().astype(int)); ds += [st] * len(Z)
    X, y, ds = np.vstack(Xs), np.concatenate(ys), np.array(ds)
    dmark = dict(zip(multi, ["o", "s", "^"]))
    fig, axes = plt.subplots(1, 2, figsize=(F.WIDTH, 2.9))
    for ax, method in zip(axes, ("t-SNE", "UMAP")):
        E = embed(X, method)
        for st in multi:
            for cls in (0, 1):
                sel = (ds == st) & (y == cls)
                ax.scatter(E[sel, 0], E[sel, 1], s=13, marker=dmark[st], color=CLASS_STYLE[cls]["color"],
                           alpha=0.7, lw=0.3, edgecolor="white")
        ax.set_title(f"{method}, all sets together ({', '.join(common)})")
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_visible(False)
    handles = [Line2D([], [], marker="o", ls="", color=CLASS_STYLE[c]["color"], label=CLASS_STYLE[c]["label"])
               for c in (0, 1)]
    handles += [Line2D([], [], marker=dmark[st], ls="", color=F.INK2, label=st) for st in multi]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    F.save(fig, "projections_joint")


if __name__ == "__main__":
    main()
