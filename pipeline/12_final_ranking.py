"""Enrichment analysis, step 1: the full final ranking (GSEA on the ranking, as in
Colombelli et al. 2022).

08_final_panel.py kept only the top k genes of the final ranking. GSEA needs the score of every gene,
so this script recomputes the final ranking with exactly the steps and the random stream of 08:

  1. training arrays as in the main run (args from the lab run's config.json);
  2. ComBat on all training arrays, label protected;
  3. the winning selector on n_bags stratified bags drawn from rng = default_rng([seed, 8]), the
     same generator 08 uses, consumed in the same order (08 draws nothing before the bags);
     the aggregated score of every gene is kept:
       mean_score: mean of the bag scores (Wilcoxon: mean |z|)  -> higher = better
       borda:      mean position across bags                    -> stored as n_genes - mean position,
                                                                   so higher = better as well
  4. checks, all fatal:
       (a) the order of these scores equals hom_efs()'s order for a fresh generator with the same
           seed (the copy of the bag loop below did not drift from efs/ensemble.py);
       (b) the top k equals the panel of the lab run (lab_results/<date>/final/<run>/panel.csv).

Also written, for reading the GSEA results only (GSEA does not use it): `direction`, the sign of the
case - control difference of the mean expression on the ComBat-corrected training arrays
(+1 = higher in endometriosis). The Wilcoxon score is |z|, so the ranking itself is direction-blind.

Run from the repository root:
  pipeline/.venv/bin/python pipeline/12_final_ranking.py --lab lab_results/2026-11-14 --run main
Output: pipeline/output/final/<run>/ranking.csv  (rank, gene, score, direction), best first.
Next:   Rscript pipeline/13_gsea.R <run>
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from efs.combat import ComBat  # noqa: E402
from efs.ensemble import hom_efs, order_from, score_all  # noqa: E402
from efs.selectors import ranks_from_scores  # noqa: E402

OUT = Path("pipeline/output")


def _load(script: str):
    """Import a numbered pipeline script as a module (names starting with a digit can't be imported)."""
    spec = importlib.util.spec_from_file_location(script.replace(".py", "").lstrip("0123456789_"),
                                                  Path(__file__).parent / script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def aggregated_scores(X: np.ndarray, y: np.ndarray, sel: str, n_bags: int,
                      rng: np.random.Generator) -> dict[str, np.ndarray]:
    """The bag loop of efs.ensemble.hom_efs for one selector, returning the aggregated values
    instead of the orders. Must consume rng exactly like hom_efs (checked in main)."""
    idx_pos, idx_neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    pos_sum = np.zeros(X.shape[1])
    score_sum = np.zeros(X.shape[1])
    for _ in range(n_bags):
        bag = np.r_[rng.choice(idx_pos, idx_pos.size), rng.choice(idx_neg, idx_neg.size)]
        scores = score_all(X[bag], y[bag], [sel])[sel]
        pos_sum += ranks_from_scores(scores)
        score_sum += scores
    return {"mean_score": score_sum / n_bags, "borda": pos_sum / n_bags}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lab", required=True, type=Path, help="lab results folder, e.g. lab_results/2026-11-14")
    ap.add_argument("--run", default="main")
    args = ap.parse_args()

    run_dir = args.lab / "runs" / args.run
    meta = json.loads((run_dir / "config.json").read_text())
    a, cfg = meta["args"], meta["config"]
    win = json.loads((run_dir / "best.json").read_text())["winner"]
    sel, method, k = win["selector"], win["method"], int(win["k_1se"])
    if method not in ("mean_score", "borda"):
        sys.exit(f"winner aggregation is {method!r}; this script handles mean_score and borda only")
    seed = cfg["seed"]

    # 1. training arrays, exactly as in the main run (same code path as 08_final_panel.py)
    sheet = pd.read_csv(OUT / "core_samples.csv", index_col=0, dtype={"batch_year": str})
    sheet = _load("04_run_cv.py").select_samples(sheet, a["controls"], a["gse6364_controls"])
    expr = pd.read_csv(OUT / f"gpl570_genes_{a['genes']}.csv.gz", index_col=0)[sheet.index]
    y = sheet["label"].to_numpy()
    assert len(sheet) == meta["n_arrays"] and int(y.sum()) == meta["n_cases"], "training set differs from the lab run"
    assert expr.shape[0] == meta["n_genes"], "gene count differs from the lab run"

    # 2. ComBat on all training arrays, label protected
    if cfg["combat"] != "none":
        expr = ComBat().fit(expr, sheet[cfg["batch_col"]], sheet[["label"]])
    X = expr.T.to_numpy()
    genes = expr.index.to_numpy()

    # 3. aggregated score of every gene (same generator and draws as 08)
    agg = aggregated_scores(X, y, sel, cfg["n_bags"], np.random.default_rng([seed, 8]))
    if method == "mean_score":
        score = agg["mean_score"]
        order = order_from(score, ascending=False)
    else:
        order = order_from(agg["borda"], ascending=True)
        score = X.shape[1] - agg["borda"]

    # 4a. same order as the library function, with a fresh generator of the same seed
    ref = hom_efs(X, y, [sel], cfg["n_bags"], np.random.default_rng([seed, 8]))[sel][method]
    assert np.array_equal(order, ref), "bag loop copy drifted from efs.ensemble.hom_efs"

    # 4b. top k = the panel the lab run produced
    panel = pd.read_csv(args.lab / "final" / args.run / "panel.csv")["gene"].tolist()
    top = genes[order[:k]].tolist()
    assert top == panel, f"top {k} {top} differs from the lab panel {panel}"

    diff = X[y == 1].mean(axis=0) - X[y == 0].mean(axis=0)
    out = pd.DataFrame({"rank": np.arange(1, len(order) + 1), "gene": genes[order],
                        "score": score[order], "direction": np.sign(diff[order]).astype(int)})
    assert out["gene"].is_unique and np.isfinite(out["score"]).all()

    dest = OUT / "final" / args.run
    dest.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest / "ranking.csv", index=False)
    print(f"{sel} / {method}: {len(out)} genes ranked; top {k} = {', '.join(top)} (matches the lab panel)")
    print(f"ties in score: {int(out['score'].duplicated().sum())} genes share a score with another gene")
    print(f"written: {dest / 'ranking.csv'}")


if __name__ == "__main__":
    main()
