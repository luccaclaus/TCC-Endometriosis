"""Pilot: is B bootstrap bags enough?

Two independent sets of bags on the same data; for B in {10, 25, 50, 100} the two aggregated
rankings (Borda) are compared with the Kuncheva index of their top-k. If they agree (index close
to 1), the randomness of the bags is negligible and B is enough. No evaluation happens here, so
using all 122 arrays (global ComBat, label protected) does not leak anything.

Run from the repository root:  pipeline/.venv/bin/python pipeline/pilot_bags.py [--bmax 200 --pairs 3 --jobs 6]
Extended version: several independent pairs of bag sets -> mean and SD of the
agreement, B up to 200.
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from efs.combat import ComBat  # noqa: E402
from efs.ensemble import order_from, score_all  # noqa: E402
from efs.selectors import ranks_from_scores  # noqa: E402

OUT = Path("pipeline/output")
SELECTORS = ["wilcoxon", "ig", "su", "variance"]
K_GRID = [5, 10, 20, 50]


def kuncheva(a: set, b: set, n: int) -> float:
    k, r = len(a), len(a & b)
    return (r * n - k * k) / (k * (n - k))


def load():
    sheet = pd.read_csv(OUT / "core_samples.csv", index_col=0, dtype={"batch_era": str})
    sheet = sheet[sheet["control_group"] != "other_pathology"]
    expr = pd.read_csv(OUT / "gpl570_genes_maxmean.csv.gz", index_col=0)[sheet.index]
    X = ComBat().fit(expr, sheet["batch_era"], sheet[["label"]]).T.to_numpy()
    return X, sheet["label"].to_numpy()


def bag_set(seed: int, b_max: int) -> dict[str, np.ndarray]:
    """Cumulative sum of positions after each bag, per selector (Borda for any prefix B)."""
    X, y = load()
    rng = np.random.default_rng(seed)
    idx_pos, idx_neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    pos = {s: np.zeros((b_max, X.shape[1]), dtype=np.float32) for s in SELECTORS}
    for b in range(b_max):
        bag = np.r_[rng.choice(idx_pos, idx_pos.size), rng.choice(idx_neg, idx_neg.size)]
        scores = score_all(X[bag], y[bag], SELECTORS)   # same call as the experiment
        for s in SELECTORS:
            pos[s][b] = ranks_from_scores(scores[s])
    print(f"seed {seed} done", flush=True)
    return {s: np.cumsum(pos[s], axis=0, dtype=np.float64) for s in SELECTORS}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bmax", type=int, default=200)
    ap.add_argument("--pairs", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    b_grid = [b for b in [10, 25, 50, 100, 150, 200, 300, 400] if b <= args.bmax]
    seeds = list(range(1, 2 * args.pairs + 1))
    with ProcessPoolExecutor(args.jobs) as ex:
        cums = dict(zip(seeds, ex.map(bag_set, seeds, [args.bmax] * len(seeds))))
    n = next(iter(cums.values()))["wilcoxon"].shape[1]

    rows = []
    for p in range(args.pairs):
        c1, c2 = cums[2 * p + 1], cums[2 * p + 2]
        for s in SELECTORS:
            for B in b_grid:
                o1 = order_from(c1[s][B - 1] / B, ascending=True)
                o2 = order_from(c2[s][B - 1] / B, ascending=True)
                for k in K_GRID:
                    rows.append({"pair": p, "selector": s, "B": B, "k": k,
                                 "kuncheva": kuncheva(set(o1[:k]), set(o2[:k]), n)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "pilot_bags_pairs.csv", index=False)
    summ = df.groupby(["selector", "k", "B"])["kuncheva"].agg(["mean", "std"]).round(3)
    summ.to_csv(OUT / "pilot_bags.csv")
    print(summ["mean"].unstack("B").to_string())
    print(summ["std"].unstack("B").to_string())


if __name__ == "__main__":
    main()
