"""Stage 3: the final panel and its external validation.

Stage 2 (04 + 05) judged the *method* and picked a winning recipe (selector, aggregation,
classifier, k). This script applies that recipe ONCE to all training arrays, which gives the panel,
and tests it on the three held-out studies, which were never used for anything before this point.

  1. Training arrays exactly as in the main run (same controls, gene collapse, batch column, B).
  2. ComBat on all training arrays, label protected (no test fold exists any more).
  3. EFS with the winning selector + aggregation on all training arrays -> top-k = THE PANEL.
  4. For each validation study:
       - panel genes the platform measures (missing ones are reported, not imputed);
       - each gene z-scored WITHIN each study (training arrays together; each validation set on
         its own), because Affymetrix, Illumina and Agilent values are not on a common scale;
       - classifier tuned by inner 5-fold CV on the training arrays and fitted on them, using only
         those genes (refit per platform);
       - scores for the validation samples -> AUC with a stratified bootstrap 95% CI, plus
         AUC-PR (average precision; secondary, chance level = share of cases)
         with the same bootstrap, sensitivity / specificity at the default threshold (SVM 0, GBM 0.5).
  5. Subsets: GSE141549 all / without medication; GSE120103 all / fertile / infertile /
     same scan day 2015-05-06 (the only day with both groups, 4 vs 4).

Validation data:
  GSE141549: authors' matrix (geo-extract/data/GSE141549_prepared), eutopic endometrium, GPL13376,
             no technical replicates -> 63 cases / 37 controls, one sample per woman; label from
             disease_stage (GSM4206083 is titled control but is stage 3). Probes -> genes by
             maxmean over these 100 samples (no labels used).
  GSE120103: output of 07_gse120103_agilent.py, arrays passing QC -> 14 / 18.
  GSE25628:  output of 07b_rma_gse25628.R (GPL571, RMA on the 14 eutopic arrays only) -> 8 / 6;
             label from `donor`. Probes -> genes with the GPL570 rule (single-gene probe sets,
             maxmean over these 14 arrays, no labels).

Caveat for the text: per-study z-scores centre each study on its own mean, which depends on its
case/control mix (79/43 training vs 63/37 vs 14/18 vs 8/6), so the reference point shifts a little.

Run from the repository root:
  pipeline/.venv/bin/python pipeline/08_final_panel.py --run main_strat5x20
  (winner read from runs/<run>/best.json; --selector/--method/--classifier/--k override it)
Outputs: pipeline/output/final/<run>/ panel.csv, predictions.csv, metrics.csv, report.txt
  panel.csv also holds, per gene and study, the standardized case-control difference (mean of the
  z-scores of cases minus controls): does each gene point the same way in every study?
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from efs.combat import ComBat  # noqa: E402
from efs.ensemble import hom_efs  # noqa: E402
from efs.evaluate import decision, fit_tuned  # noqa: E402

OUT = Path("pipeline/output")
G141549 = Path("geo-extract/data/GSE141549_prepared")
G25628 = Path("geo-extract/data/GSE25628")


def _load(script: str):
    """Import a numbered pipeline script as a module (names starting with a digit can't be imported)."""
    spec = importlib.util.spec_from_file_location(script.replace(".py", "").lstrip("0123456789_"),
                                                  Path(__file__).parent / script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_gse141549(genes: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    s = pd.read_csv(G141549 / "GSE141549_samples.csv", index_col=0)
    keep = ((s["tissue_clean"] == "Endometrium") & s["platform"].str.contains("GPL13376")
            & ~s["is_replicate"].astype(bool))
    s = s[keep]
    sheet = pd.DataFrame({
        "label": (s["disease_stage"].astype(str) != "Healthy").astype(int),
        "medication": s["cycle_phase"] == "medication",
        "subject_id": s["subject_id"],
    }, index=s.index)
    assert sheet["subject_id"].is_unique, "GSE141549: expected one sample per woman"
    m = pd.read_csv(G141549 / "GSE141549_expression_matrix_annotated.csv.gz", index_col=0)
    symbols = m.pop("gene_symbol")
    m = m[sheet.index]
    expr = _load("03_collapse_genes.py").collapse_to_genes(m, symbols, genes)
    return expr, sheet


def load_gse120103(genes: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    s = pd.read_csv(OUT / "gse120103_samples.csv", index_col=0)
    s = s[s["qc_pass"].astype(bool)]
    expr = pd.read_csv(OUT / f"gse120103_genes_{genes}.csv.gz", index_col=0)[s.index]
    return expr, s[["label", "fertility", "scan_date"]]


def load_gse25628(genes: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    s = pd.read_csv(OUT / "gse25628_samples.csv", index_col=0)
    m = pd.read_csv(OUT / "gse25628_rma.csv.gz", index_col=0)[s.index]
    annot = pd.read_csv(G25628 / "GSE25628_platform_GPL571_probe_to_gene.csv.gz", index_col="probe_id")
    symbols = annot["gene_symbol"].where(~annot["gene_symbol_all"].str.contains("///", na=False))
    expr = _load("03_collapse_genes.py").collapse_to_genes(m, symbols, genes)
    return expr, s[["label"]]


def zscore(expr: pd.DataFrame) -> pd.DataFrame:
    """Per gene, across the arrays of one study (genes x arrays)."""
    sd = expr.std(axis=1, ddof=1).replace(0, 1.0)
    return expr.sub(expr.mean(axis=1), axis=0).div(sd, axis=0)


def boot_ci(y: np.ndarray, s: np.ndarray, rng: np.random.Generator, n: int = 2000) -> dict:
    """Percentile 95% CIs of AUC and AUC-PR from one bootstrap that resamples cases and controls
    separately (so every replicate has the study's case share, i.e. the same AUC-PR chance level)."""
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    auc, ap = [], []
    for _ in range(n):
        i = np.r_[rng.choice(pos, pos.size), rng.choice(neg, neg.size)]
        auc.append(roc_auc_score(y[i], s[i]))
        ap.append(average_precision_score(y[i], s[i]))
    lo, hi = (2.5, 97.5)
    return {"auc_ci_low": float(np.percentile(auc, lo)), "auc_ci_high": float(np.percentile(auc, hi)),
            "aucpr_ci_low": float(np.percentile(ap, lo)), "aucpr_ci_high": float(np.percentile(ap, hi))}


def metrics(y: np.ndarray, s: np.ndarray, p: np.ndarray, rng) -> dict:
    if len(np.unique(y)) < 2:
        return {"n_cases": int(y.sum()), "n_controls": int((y == 0).sum())}
    ci = boot_ci(y, s, rng)
    return {"n_cases": int(y.sum()), "n_controls": int((y == 0).sum()),
            "auc": roc_auc_score(y, s), "auc_ci_low": ci["auc_ci_low"], "auc_ci_high": ci["auc_ci_high"],
            "aucpr": average_precision_score(y, s), "aucpr_ci_low": ci["aucpr_ci_low"],
            "aucpr_ci_high": ci["aucpr_ci_high"], "aucpr_chance": float(y.mean()),
            "sens": float(((p == 1) & (y == 1)).sum() / (y == 1).sum()),
            "spec": float(((p == 0) & (y == 0)).sum() / (y == 0).sum())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="main CV run whose settings and winner are used")
    ap.add_argument("--selector")
    ap.add_argument("--method", choices=["borda", "mean_score", "single"])
    ap.add_argument("--classifier", choices=["svm", "gbm"])
    ap.add_argument("--k", type=int)
    args = ap.parse_args()

    run = OUT / "runs" / args.run
    meta = json.loads((run / "config.json").read_text())
    a, cfg = meta["args"], meta["config"]
    win = json.loads((run / "best.json").read_text())["winner"]
    sel = args.selector or win["selector"]
    method = args.method or win["method"]
    clf = args.classifier or win["classifier"]
    k = args.k or int(win["k_1se"])
    seed = cfg["seed"]
    rng = np.random.default_rng([seed, 8])

    # 1. training arrays, exactly as in the main run
    sheet = pd.read_csv(OUT / "core_samples.csv", index_col=0, dtype={"batch_year": str})
    sheet = _load("04_run_cv.py").select_samples(sheet, a["controls"], a["gse6364_controls"])
    expr = pd.read_csv(OUT / f"gpl570_genes_{a['genes']}.csv.gz", index_col=0)[sheet.index]
    y = sheet["label"].to_numpy()

    # 2. ComBat on all training arrays, label protected
    if cfg["combat"] != "none":
        expr = ComBat().fit(expr, sheet[cfg["batch_col"]], sheet[["label"]])

    # 3. the panel
    orders = hom_efs(expr.T.to_numpy(), y, [sel], cfg["n_bags"], rng)
    panel = expr.index.to_numpy()[orders[sel][method][:k]]

    studies = {"GSE141549": load_gse141549(a["genes"]), "GSE120103": load_gse120103(a["genes"]),
               "GSE25628": load_gse25628(a["genes"])}
    panel_df = pd.DataFrame({"rank": np.arange(1, k + 1), "gene": panel})
    def effect(e: pd.DataFrame, lab: np.ndarray) -> pd.Series:
        z = zscore(e.reindex(panel))
        return z.loc[:, lab == 1].mean(axis=1) - z.loc[:, lab == 0].mean(axis=1)

    panel_df["d_training"] = effect(expr, y).to_numpy()
    for name, (vexpr, vsheet) in studies.items():
        panel_df[f"in_{name}"] = panel_df["gene"].isin(vexpr.index)
        panel_df[f"d_{name}"] = effect(vexpr, vsheet["label"].to_numpy()).to_numpy()

    dest = OUT / "final" / args.run
    dest.mkdir(parents=True, exist_ok=True)
    panel_df.to_csv(dest / "panel.csv", index=False)

    train_z = zscore(expr)
    preds, rows, report = [], [], [f"recipe: {sel} / {method} / {clf}, k = {k} "
                                   f"(run {args.run}; B = {cfg['n_bags']}; {len(sheet)} training arrays, "
                                   f"{int(y.sum())} cases)", f"panel: {', '.join(panel)}", ""]

    # 4. each validation study: available panel genes, per-study z-scores, refit, predict
    for name, (vexpr, vsheet) in studies.items():
        genes = [g for g in panel if g in vexpr.index]
        missing = [g for g in panel if g not in vexpr.index]
        if not genes:                      # platform measures none of the panel: nothing to refit
            report.append(f"{name}: 0/{k} panel genes measured -> not evaluated")
            rows.append({"study": name, "subset": "all", "n_genes": 0,
                         "n_cases": int(vsheet["label"].sum()),
                         "n_controls": int((vsheet["label"] == 0).sum())})
            continue
        model, params = fit_tuned(clf, train_z.loc[genes].T.to_numpy(), y, seed, 5)
        Xv = zscore(vexpr.loc[genes]).T.to_numpy()
        vy = vsheet["label"].to_numpy()
        score, pred = decision(model, Xv), model.predict(Xv)
        preds.append(pd.DataFrame({"study": name, "sample": vsheet.index, "y_true": vy,
                                   "score": score, "y_pred": pred}).join(
            vsheet.drop(columns="label").reset_index(drop=True)))
        report.append(f"{name}: {len(genes)}/{k} panel genes measured"
                      + (f" (missing: {', '.join(missing)})" if missing else "")
                      + f"; tuned params {params}")

        # 5. subsets
        if name == "GSE141549":
            subsets = {"all": np.ones(len(vy), bool),
                       "no_medication": ~vsheet["medication"].to_numpy()}
        elif name == "GSE120103":
            subsets = {"all": np.ones(len(vy), bool),
                       "fertile": (vsheet["fertility"] == "fertile").to_numpy(),
                       "infertile": (vsheet["fertility"] == "infertile").to_numpy(),
                       "scan_2015-05-06": (vsheet["scan_date"] == "2015-05-06").to_numpy()}
        else:
            subsets = {"all": np.ones(len(vy), bool)}
        for sub, mask in subsets.items():
            rows.append({"study": name, "subset": sub, "n_genes": len(genes),
                         **metrics(vy[mask], score[mask], pred[mask], rng)})

    met = pd.DataFrame(rows)
    pd.concat(preds, ignore_index=True).to_csv(dest / "predictions.csv", index=False)
    met.to_csv(dest / "metrics.csv", index=False)
    report += ["", met.round(3).to_string(index=False), "",
               "case - control difference per gene (SD units), same sign = same direction:",
               panel_df.round(2).to_string(index=False)]
    (dest / "report.txt").write_text("\n".join(report) + "\n")
    print("\n".join(report))


if __name__ == "__main__":
    main()
