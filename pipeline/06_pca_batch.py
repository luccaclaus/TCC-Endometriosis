"""PCA before and after ComBat, coloured by scan run, shaped by label.

The figure uses one global ComBat on all arrays (label protected). That is fine for a picture
of the batch structure; the experiment itself fits ComBat inside each fold.

Run from the repository root:  pipeline/.venv/bin/python pipeline/06_pca_batch.py [--batch batch_year|batch_era]
                                    [--controls all|no-pathology]
--controls no-pathology (default) = the 122 main arrays: 79 cases + 34 no-pathology GSE51981
controls + 9 GSE6364 controls (same filter as 04_run_cv.py --controls no-pathology
--gse6364-controls keep). --controls all = all 159 arrays.
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from efs.combat import ComBat  # noqa: E402

OUT = Path("pipeline/output")


def pca(data: pd.DataFrame, n: int = 3):
    x = data.T.to_numpy()
    x = x - x.mean(axis=0)
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    return u[:, :n] * s[:n], (s**2 / (s**2).sum())[:n]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", choices=["batch_year", "batch_era"], default="batch_era")
    ap.add_argument("--controls", choices=["all", "no-pathology"], default="no-pathology")
    args = ap.parse_args()

    sheet = pd.read_csv(OUT / "core_samples.csv", index_col=0, dtype={args.batch: str})
    if args.controls == "no-pathology":
        sheet = sheet[sheet["control_group"] != "other_pathology"]
    print(f"{len(sheet)} arrays ({int(sheet['label'].sum())} cases)")
    expr = pd.read_csv(OUT / "gpl570_genes_maxmean.csv.gz", index_col=0)[sheet.index]
    after = ComBat().fit(expr, sheet[args.batch], sheet[["label"]])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    rows = []
    for ax, (title, data) in zip(axes, [("Before ComBat", expr), ("After ComBat", after)]):
        pcs, var = pca(data)
        for lv, colour in zip(sorted(sheet[args.batch].unique()), plt.cm.tab10.colors):
            for lab, marker in [(0, "o"), (1, "^")]:
                m = ((sheet[args.batch] == lv) & (sheet["label"] == lab)).to_numpy()
                if not m.any():
                    continue
                ax.scatter(pcs[m, 0], pcs[m, 1], c=[colour], marker=marker, s=22, alpha=0.8,
                           label=f"{lv}, {'case' if lab else 'control'}")
        ax.set_title(title)
        ax.set_xlabel(f"PC1 ({var[0]:.1%})")
        ax.set_ylabel(f"PC2 ({var[1]:.1%})")
        rows.append({"matrix": title, "pc1": var[0], "pc2": var[1], "pc3": var[2]})
    axes[1].legend(fontsize=7, ncol=2, loc="best")
    fig.tight_layout()
    fig.savefig(OUT / f"pca_combat_{args.batch}_{args.controls}.png", dpi=150)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
