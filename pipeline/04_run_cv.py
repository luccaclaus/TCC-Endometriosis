"""The EFS experiment on the Affymetrix core (GSE51981 + GSE6364-unique).

The open data decisions are flags with no default, so a run can't silently pick one:
  --controls all           71 GSE51981 controls (no endometriosis) + the 9 GSE6364 "normal"
  --controls no-pathology  only the 34 GSE51981 controls without uterine/pelvic pathology;
                           then --gse6364-controls keep|drop is required too, because GSE6364
                           records no pathology field for its 9 controls.

CV schemes (--cv):
  stratified   repeated stratified k-fold (the standard estimate)
  lobo         leave-one-batch-out over --batch (scan run): the held-out run is unseen by
               ComBat, which estimates it from the test arrays alone, label-free
  loso         leave-one-series-out: train GSE51981, test the 11 GSE6364 arrays (one fold)

Outputs go to pipeline/output/runs/<name>/: config.json, predictions.csv.gz, rankings.csv.gz.

Example (from the repository root):
  pipeline/.venv/bin/python pipeline/04_run_cv.py --controls all --cv stratified \\
      --folds 5 --repeats 1 --jobs 4 --name dryrun
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import RepeatedStratifiedKFold

sys.path.insert(0, str(Path(__file__).parent))
from efs.combat import ComBat  # noqa: E402
from efs.evaluate import Config, run_fold  # noqa: E402

OUT = Path("pipeline/output")


def select_samples(sheet: pd.DataFrame, controls: str, gse6364_controls: str | None) -> pd.DataFrame:
    if controls == "all":
        return sheet
    if gse6364_controls is None:
        sys.exit("--controls no-pathology needs --gse6364-controls keep|drop (open decision)")
    keep = (sheet["label"] == 1) | (sheet["control_group"] == "no_pathology")
    if gse6364_controls == "keep":
        keep |= sheet["control_group"] == "gse6364_normal"
    return sheet[keep]


def folds(sheet: pd.DataFrame, args) -> list[tuple[str, np.ndarray, np.ndarray]]:
    y = sheet["label"].to_numpy()
    if args.cv == "stratified":
        cv = RepeatedStratifiedKFold(n_splits=args.folds, n_repeats=args.repeats, random_state=args.seed)
        return [(f"r{i // args.folds}f{i % args.folds}", tr, te)
                for i, (tr, te) in enumerate(cv.split(np.zeros(len(y)), y))]
    groups = sheet[args.batch if args.cv == "lobo" else "gse"].to_numpy()
    out = []
    for g in np.unique(groups):
        if args.cv == "loso" and g != "GSE6364":
            continue                    # training on 11 arrays to test 148 says nothing
        if args.cv == "lobo" and len(np.unique(y[groups == g])) < 2:
            # Hold out only runs with both classes. ComBat must
            # estimate an unseen run from its own arrays without labels, so in a one-class run
            # (2009: 46/0) or a near one-class run it would remove the class signal itself.
            # 2010 (2/15) is excluded below. The 2009 question is answered by --drop-batch 2009.
            continue
        if args.cv == "lobo" and min((y[groups == g] == c).sum() for c in (0, 1)) < 5:
            continue                    # 2010: 2 cases / 15 controls -> near one-class
        out.append((f"out_{g}", np.flatnonzero(groups != g), np.flatnonzero(groups == g)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--controls", choices=["all", "no-pathology"], required=True)
    ap.add_argument("--gse6364-controls", choices=["keep", "drop"])
    ap.add_argument("--genes", choices=["maxmean", "mean"], default="maxmean")
    ap.add_argument("--batch", choices=["batch_year", "batch_era"], default="batch_era")
    ap.add_argument("--combat", choices=["foldwise", "global", "none"], default="foldwise")
    ap.add_argument("--cv", choices=["stratified", "lobo", "loso"], default="stratified")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--bags", type=int, default=100)
    ap.add_argument("--kmax", type=int, default=50)
    ap.add_argument("--inner-folds", type=int, default=5,
                    help="inner CV for hyperparameter tuning; 0 = fixed defaults (debug only)")
    ap.add_argument("--selectors", default="wilcoxon,ig,su,variance")
    ap.add_argument("--classifiers", default="svm,gbm")
    ap.add_argument("--seed", type=int, default=20261027)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--max-genes", type=int, default=0, help="debug: keep the first N genes only")
    ap.add_argument("--drop-batch", default="",
                    help="sensitivity: remove the arrays of this scan run before the CV (e.g. 2009)")
    ap.add_argument("--name", required=True)
    args = ap.parse_args()

    sheet = pd.read_csv(OUT / "core_samples.csv", index_col=0, dtype={"batch_year": str})
    sheet = select_samples(sheet, args.controls, args.gse6364_controls)
    if args.drop_batch:
        sheet = sheet[sheet[args.batch].astype(str) != args.drop_batch]
    expr = pd.read_csv(OUT / f"gpl570_genes_{args.genes}.csv.gz", index_col=0)[sheet.index]
    if args.max_genes:
        expr = expr.iloc[: args.max_genes]

    cfg = Config(selectors=args.selectors.split(","), classifiers=args.classifiers.split(","),
                 n_bags=args.bags, k_max=args.kmax, inner_folds=args.inner_folds,
                 combat=args.combat, batch_col=args.batch,
                 seed=args.seed)
    if args.combat == "global":         # Nygaard-style comparison: sees every label once
        expr = ComBat().fit(expr, sheet[args.batch], sheet[["label"]])

    run_dir = OUT / "runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    meta = {"args": vars(args), "config": asdict(cfg), "n_arrays": len(sheet),
            "n_cases": int(sheet["label"].sum()), "n_genes": len(expr)}
    (run_dir / "config.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: meta[k] for k in ["n_arrays", "n_cases", "n_genes"]}))

    splits = folds(sheet, args)
    t = time.perf_counter()
    results = Parallel(n_jobs=args.jobs, verbose=10)(
        delayed(run_fold)(name, tr, te, expr, sheet, cfg) for name, tr, te in splits
    )
    preds = pd.concat([r[0] for r in results], ignore_index=True)
    ranks = pd.concat([r[1] for r in results], ignore_index=True)
    preds.to_csv(run_dir / "predictions.csv.gz", index=False)
    ranks.to_csv(run_dir / "rankings.csv.gz", index=False)
    print(f"{len(splits)} folds in {time.perf_counter() - t:.0f}s -> {run_dir}")


if __name__ == "__main__":
    main()
